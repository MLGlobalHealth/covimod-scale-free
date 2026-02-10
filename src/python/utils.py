import os
import re
import sys
import shutil
import logging
import platform
import subprocess
import numpy as np
import pandas as pd
import arviz as az
from xarray import Dataset
from cmdstanpy import CmdStanModel, from_csv
from cmdstanpy.stanfit import CmdStanGQ, CmdStanMCMC
from pathlib import Path
from shutil import copy, move
from datetime import datetime
from termcolor import colored

import scipy.stats as stats
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, zeta, logsumexp

import plotly.graph_objects as go
import plotly.io as pio

from IPython import get_ipython
from IPython.display import display

if platform.system() in ("Windows", "Darwin", "Linux"):
    from cmdstanpy import cmdstan_path, set_cmdstan_path
    set_cmdstan_path(os.path.join(os.path.expanduser("~"),'.cmdstan','cmdstan-2.35.0'))
    print("utils.py: cmdstan_path = ", cmdstan_path())

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message="The default of observed=False is deprecated")
pd.options.plotting.backend = "plotly"


# https://siegal.bio.nyu.edu/color-palette/
# https://www.reed.edu/economics/parker/311/Creating-Color-Blind-Accessible-Figures-ProfHacker---Blogs---The-Chronicle-of-Higher-Education.pdf
color_palette = ["#D55E00", "#009E73",  "#CC79A7", "#F0E442", "#56B4E9"]
wave_group_levels = ["1-2", "3-12", "13-20", "21-25", "26-33"]

# -------------------------- Plotly theme --------------------------
theme_bw = go.layout.Template()
theme_bw.layout = go.Layout(
    plot_bgcolor='white',
    paper_bgcolor='white',

    font=dict(
        family="Arial",
        color="black"
    ),
    xaxis=dict(
        showline=True,
        mirror=True,
        linecolor='black',
        gridcolor='lightgrey',

    ),
    yaxis=dict(
        showline=True,
        mirror=True,
        linecolor='black',
        gridcolor='lightgrey',

    ),

)
pio.templates.default = theme_bw


def update_theme(fig):
    # convert plotly theme to ggplot2 theme
    # https://community.plotly.com/t/change-the-background-colour-and-or-theme/66799
    fig.update_layout(
        plot_bgcolor='white'
    )
    fig.update_xaxes(
        showline=True,
        mirror=True,
        ticks="outside",
        linecolor='black',
        gridcolor='lightgrey'
    )
    fig.update_yaxes(
        showline=True,
        mirror=True,
        ticks="outside",
        linecolor='black',
        gridcolor='lightgrey'
    )
    return fig






# -------------------------- cmdstanpy related functions --------------------------


def set_cuda_visible_device(device_idx=None):
    if platform.system() == "Windows":
        print("set_cuda_visible_device is not supported on Windows.")
        return

    if isinstance(device_idx, int):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device_idx)
        print(f"CUDA_VISIBLE_DEVICES set to GPU: {colored(device_idx, 'yellow')}")
    elif device_idx is None:
        try:
            subprocess.check_output("nvidia-smi", shell=True, stderr=subprocess.DEVNULL)
            cmd = (
                "nvidia-smi --query-gpu=memory.free,index --format=csv,nounits,noheader | "
                "sort -nr | head -1 | awk '{ print $NF }'"
            )
            gpu_index = subprocess.check_output(cmd, shell=True, text=True).strip()
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_index
            print(f"CUDA_VISIBLE_DEVICES set to GPU: {colored(gpu_index, 'yellow')}")

        except FileNotFoundError:
            print("nvidia-smi not found. No NVIDIA GPU detected.")
        except subprocess.CalledProcessError:
            print("Failed to retrieve GPU information. Ensure NVIDIA drivers are installed.")
        except Exception as e:
            print(f"Unexpected error: {e}")




def merge_hdi(fit, name, prob):
    """
    Given a fit object, merge the median and hdi into a single dataframe.

    Args:
        fit (Union[Dataset, CmdStanGQ]): The fit object containing the MCMC samples.
        name (str): The name of the variable within the fit object to analyze.

    Returns:
        DataFrame: A dataframe containing the median and 90% HDI for the specified variable.
    """
    if isinstance(fit, Dataset):
        az_data = fit[name]
    elif isinstance(fit, CmdStanGQ) or isinstance(fit, CmdStanMCMC):
        az_data = fit.draws_xr(name)
    elif isinstance(fit, az.InferenceData):
        az_data = fit.posterior[name]
    else:
        raise TypeError("Unsupported fit object type.")

    if len(az_data.dims) == 2:
        median = az_data.to_dataframe().reset_index().drop(columns=['chain', 'draw']).median()[name]
        hdi_data = az.hdi(az_data, hdi_prob=prob).to_dataframe().reset_index()
        data = pd.DataFrame({
            name+'_dim_0': [0],
            'median': [median],
            'lower': [hdi_data.loc[hdi_data['hdi'] == 'lower', name].values[0]],
            'higher': [hdi_data.loc[hdi_data['hdi'] == 'higher', name].values[0]],
        })
    else:
        dims = len(az_data.dims) - 2
        index = [name+'_dim_'+str(i) for i in range(dims)]
        data_hdi = az.hdi(az_data, hdi_prob=prob).to_dataframe().reset_index()
        data_hdi = data_hdi.pivot(index=index, columns='hdi', values=name)
        data_hdi = data_hdi.reset_index()
        lower_col = data_hdi.pop('lower')
        data_hdi.insert(data_hdi.columns.get_loc('higher'), 'lower', lower_col)

        data = az_data.to_dataframe().reset_index().drop(columns=['chain', 'draw'])
        data = data.groupby(index).median().reset_index().rename(columns={name:'median'})
        data = pd.merge(data, data_hdi, how='left', on=index)
    return data




class stan_model:
    """
    A wrapper for cmdstanpy that makes creating, executing and analyzing models easier.
    """
    def __init__(self, stan_file, python_file=None, recover=False, stan_data=None, stan_save_dir=None):
        """
        Initializes the stan_model with the necessary parameters and configurations.
        """
        self.stan_file = Path(stan_file)
        self.stan_dir = self.stan_file.parent
        self.stan_name = self.stan_file.stem
        self.recover = recover
        self.python_file = python_file
        self.stan_tmp_dir = self.stan_dir / f"{self.stan_name}_tmp_{str(datetime.now().strftime('%Y%m%d%H%M%S'))}"
        self.log_file = self.stan_tmp_dir / f"{self.stan_name}.log"

        pattern = r'^[a-zA-Z_][a-zA-Z0-9_]*$'
        if not re.fullmatch(pattern, self.stan_name):
            raise ValueError("The Stan file name must be a valid C++ namespace name.")

        if self.python_file is None:
            if '__vsc_ipynb_file__' in globals():
                #run in vscode interactive environment
                self.python_file = __vsc_ipynb_file__
            else:
                # run in python script
                self.python_file = os.path.abspath(sys.argv[0])

        if self.recover:
            if stan_data is None:
                raise Exception("stan_data cannot be None when recover is True.")
            if stan_save_dir is None:
                raise Exception("stan_save_dir cannot be None when recover is True.")
            self.recover_from_csv(stan_data, stan_save_dir)

    def recover_from_csv(self, stan_data, stan_save_dir):
        """
        Recovers model fitting from saved CSV files.
        """
        self.stan_data = stan_data
        if Path(stan_save_dir).is_dir():
            self.stan_save_dir = Path(stan_save_dir)
            self.stan_file = Path([str(file) for file in self.stan_save_dir.glob('*.stan')][0])
            self.stan_name = self.stan_file.stem
            self.log_file = self.stan_save_dir / f"{self.stan_name}.log"
        else:
            raise Exception(f"{stan_save_dir} is not a valid directory.")

        # Extract timestamps from the files and use files with the latest timestamp
        all_csv_files = [str(file) for file in self.stan_save_dir.glob('*.csv')]
        pattern = r"(\d{9,})"  # Matches timestamps like 20230825094535
        timestamps = [int(re.search(pattern, file).group(1)) for file in all_csv_files if re.search(pattern, file)]
        latest_timestamp = max(timestamps)
        self.csv_files = [file for file in all_csv_files if str(latest_timestamp) in Path(file).stem]
        print('Recover fitting from csv files:')
        for file in self.csv_files:
            print(file)
        self.fit = from_csv([str(f) for f in self.csv_files], method='sample') # must be str
        self.df = self.fit.draws_pd()
        self.fit_to_inference_data()
        if not self.is_ipython():
            display(self.df)
            display(self.az_data)

    def fit_to_inference_data(self):
        """
        Converts the cmdstanpy fit object to an ArviZ InferenceData object.
        """
        var_names = np.array(self.fit.column_names)
        var_names = var_names[~np.char.endswith(var_names, "__")]
        if_log_lik = "log_lik" if (np.sum(np.char.startswith(var_names, "log_lik"))>=1) else None
        if_y_hat =  "y_rep" if (np.sum(np.char.startswith(var_names, "y_rep"))>=1) else None

        coords_dict = {
            "age": np.arange(0, 86),
            "wave": ["1-2", "3-12", "13-20", "21-25", "26-33"],
            }

        r = re.compile(r'\[\d+(,\d+)*\]$')
        remove_ending = np.vectorize(lambda x: r.sub('', x))
        var_names = remove_ending(var_names)
        unique_params, counts = np.unique(var_names, return_counts=True)
        dims_dict = {}
        for param, count in zip(unique_params, counts):
            if count > 1:
                # match count with the value length in coords_dict, return the key, add to dims_dict
                dims_dict[param] = [key for key, value in coords_dict.items() if len(value) == count]
        dims_dict = {str(key): value for key, value in dims_dict.items()} # convert np.str_ to str
        print(dims_dict)
        self.dims_dict = dims_dict
        self.az_data = az.from_cmdstanpy(
            posterior=self.fit,
            posterior_predictive=if_y_hat,
            log_likelihood=if_log_lik,
            observed_data={"y": self.stan_data["y"] if "y" in self.stan_data else self.stan_data["z"]},
            coords=coords_dict,
            dims=dims_dict,
            save_warmup=True,
        )
        if not self.recover:
            self.fit.draws_xr([k for k in self.dims_dict.keys() if not re.search(r'y_rep|log_lik', k)]).to_netcdf(self.stan_tmp_dir / "parameters.nc")
        if if_log_lik:
            self.loo = az.loo(self.az_data, pointwise=True, scale="log")
            self.waic = az.waic(self.az_data, pointwise=True, scale="log") #A higher log-score indicates a model with better predictive accuracy
            print(self.loo)
            print(self.waic)


    def compile(self, user_header=None, stanc_options=None, cpp_options=None, **kwargs):
        """
        Compiles the Stan model, making it ready for sampling.
        """
        if user_header is not None:
            bnb_hpp_dir = user_header.parent / 'bnb'
            for file in Path(bnb_hpp_dir).rglob('*.hpp'):
                self.change_namespace(file, self.stan_name)

        # mkdir self.stan_tmp_dir
        self.stan_tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            # copy python file and stan file
            copy(self.stan_file, self.stan_tmp_dir)
            copy(self.python_file, self.stan_tmp_dir)
            # update self.stan_file
            self.stan_file = self.stan_tmp_dir / self.stan_file.name
        except Exception as e:
            print(colored("Error occurred during copying the stan file and python file", "yellow"))
            shutil.rmtree(self.stan_tmp_dir)
            raise e

        self.cmdstanpy_logger = logging.getLogger("cmdstanpy")
        self.cmdstanpy_logger.handlers = []
        self.cmdstanpy_logger.setLevel(logging.DEBUG)
        self.handler = logging.FileHandler(self.log_file) #create log file
        self.handler.setLevel(logging.DEBUG)
        self.handler.setFormatter(
            logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                "%H:%M:%S",
            )
        )
        self.cmdstanpy_logger.addHandler(self.handler)

        # deep copy stanc_options and cpp_options to avoid modification in CmdStanModel
        import copy as _copy
        stanc_options_copy = _copy.deepcopy(stanc_options) if stanc_options is not None else None
        cpp_options_copy   = _copy.deepcopy(cpp_options)   if cpp_options is not None   else None

        try: # compile the model
            print(f"{colored('model starts to compile', 'yellow')}")
            self.model = CmdStanModel(stan_file=self.stan_file,
                                    user_header=user_header,
                                    stanc_options=stanc_options_copy,
                                    cpp_options=cpp_options_copy,
                                    **kwargs)
        except Exception as e:
            # self.cmdstanpy_logger.removeHandler(self.handler)
            # os.remove(self.log_file)
            print(colored("Error occurred during model compilation, removed the tmp dir", "yellow"))
            shutil.rmtree(self.stan_tmp_dir)
            raise e

        self.cmdstanpy_logger.removeHandler(self.handler)

    def change_namespace(self, user_header, name):
        """
        Modifies the namespace in the user-provided header files, necessary in Stan.
        """
        filepath = user_header
        with open(filepath, 'r', encoding='utf-8') as file:
            lines = file.readlines()
        with open(filepath, "w", encoding='utf-8') as file:
            for line in lines:
                # Matches all characters except a single space character
                match = re.match(r'^namespace (\S+)_model_namespace {$', line)
                if match:
                    new_line = f'namespace {name}_model_namespace {{\n'
                    file.write(new_line)
                else:
                    file.write(line)

    @staticmethod
    def is_ipython():
        try:
            shell = get_ipython().__class__.__name__
            if shell == 'ZMQInteractiveShell':
                return True   # Jupyter notebook or qtconsole
            elif shell == 'TerminalInteractiveShell':
                return True  # Terminal running IPython
            else:
                return False  # Other type (?)
        except NameError:
            return False

    def sample(self, stan_data, **kwargs):
        """
        Samples from the posterior distribution of the compiled Stan model, and print the summary.
        """
        self.stan_data = stan_data

        self.cmdstanpy_logger.addHandler(self.handler)

        logger = logging.getLogger('cmdstanpy_wrapper')
        logger.setLevel(logging.INFO)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)

        log_file = self.stan_tmp_dir / f"{self.stan_name}_stream.log"
        file_handler = logging.FileHandler(log_file, mode='w')
        file_handler.setLevel(logging.INFO)

        formatter = logging.Formatter('%(asctime)s %(message)s', datefmt='%H:%M')
        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

        class StreamToLogger:
            def __init__(self, logger, log_level):
                self.logger = logger
                self.log_level = log_level
                self.linebuf = ''

            def write(self, buf):
                pattern = re.compile(r"^Chain \[\d\]$")
                for line in buf.rstrip().splitlines():
                    if pattern.match(line.strip()):
                        self.chain_count += 1
                        if self.chain_count <= 2:
                            self.logger.log(self.log_level, line.rstrip())
                    else:
                        self.chain_count = 0
                        self.logger.log(self.log_level, line.rstrip())

            def flush(self):
                pass

        stdout_logger = StreamToLogger(logger, logging.INFO)
        stderr_logger = StreamToLogger(logger, logging.ERROR)
        sys.stdout = stdout_logger
        sys.stderr = stderr_logger

        try:
            print(colored('model compilation finished, starts to sample', 'yellow'))
            self.fit = self.model.sample(data=self.stan_data, **kwargs)
            print(colored('sampling completed', 'yellow'))
        except Exception as e:
            print(f"Sampling error: {e}")
        finally:
            logger.info('Sampling completed')

            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__

            logger.removeHandler(console_handler)
            file_handler.close()

        separator = "=" * 100
        self.cmdstanpy_logger.debug(separator)
        self.cmdstanpy_logger.debug("="*40+" Sampling completed "+"="*40)
        self.cmdstanpy_logger.debug(separator)

        for index, file_path in enumerate(self.fit.runset.stdout_files, start=1):
            with open(file_path, 'r', encoding='utf-8') as out_file:
                content = out_file.read()
                self.cmdstanpy_logger.debug('Runset Stdout Files (self.fit.runset.stdout_files[%d]): %s', index, content)

        # if hasattr(self, 'fit') and self.stan_data['N'] < 100000:
        if hasattr(self, 'fit'):
            # self.df = self.fit.draws_pd()
            self.fit_to_inference_data()
            if self.is_ipython():
                # display(self.df)
                display(self.az_data)

            if hasattr(self, "df"):
                self.cmdstanpy_logger.debug("DataFrame (self.df):\n%s", self.df)
            if hasattr(self, "loo"):
                self.cmdstanpy_logger.debug("LOO (self.loo):\n%s", self.loo)
            if hasattr(self, "waic"):
                self.cmdstanpy_logger.debug("WAIC (self.waic):\n%s", self.waic)

        self.cmdstanpy_logger.removeHandler(self.handler)
        self.handler.close()
        logging.shutdown()

    def clean(self, gq=False):
        """
        Cleans the temporary files generated during the sampling process.
        """
        if platform.system() == "Windows":
            exe_extension = ".exe"
        else:
            exe_extension = ""
        if gq == True:
            self.exe_file_gq = os.path.join(self.stan_dir, self.stan_name_gq+exe_extension)
            self.hpp_file_gq = os.path.join(self.stan_dir, self.stan_name_gq+".hpp")
            if os.path.isfile(self.exe_file_gq):
                os.remove(self.exe_file_gq)
            if os.path.isfile(self.hpp_file_gq):
                os.remove(self.hpp_file_gq)
        else:
            self.exe_file = str(self.stan_save_dir / f"{self.stan_name}{exe_extension}")
            self.hpp_file = str(self.stan_save_dir / f"{self.stan_name}.hpp")
            if os.path.isfile(self.exe_file):
                os.remove(self.exe_file)
            if os.path.isfile(self.hpp_file):
                os.remove(self.hpp_file)


    def diagnose(self):
        """
        Diagnoses the fit object and displays the results.
        """
        print(colored('Start diagnosing the fit', 'yellow'))
        self.diagnosis = self.fit.diagnose()
        print(self.diagnosis)
        print(self.diagnosis, file=open(self.log_file, "a"))


    def save(self, dir=None):
        """
        Saves the fit objects and outputs to specified directories.
        """
        def get_timestamp():
            timestamp_regex = re.compile(r'\d{14}(_\d+)?\.csv')
            match = timestamp_regex.search(self.fit.runset.csv_files[0])
            return match.group()[0:14]

        timestamp = get_timestamp()
        self.stan_save_dir = self.stan_dir / f"{self.stan_name}_{timestamp}"
        self.stan_tmp_dir.rename(self.stan_save_dir)
        self.log_file = self.stan_save_dir / f"{self.stan_name}.log"

        self.fit.save_csvfiles(dir=self.stan_save_dir)
        self.csv_files = self.fit.runset.csv_files
        self.clean()

        if dir is not None:
            move(self.stan_save_dir, dir)
            self.stan_save_dir = Path(dir) / self.stan_save_dir.name


    def compile_gq(self, stan_file_gq, user_header, stanc_options, **kwargs):
        """
        Runs the generalized quantile estimation on the compiled Stan model.
        """
        self.stan_file_gq = stan_file_gq
        self.stan_dir_gq = os.path.dirname(stan_file_gq)
        self.stan_name_gq = os.path.basename(stan_file_gq).split(".")[0]
        if user_header is not None:
            bnb_hpp_dir = user_header.parent / 'bnb'
            for file in Path(bnb_hpp_dir).rglob('*.hpp'):
                self.change_namespace(file, self.stan_name_gq)
        self.model_gq = CmdStanModel(stan_file=self.stan_file_gq,
                                    user_header=user_header, stanc_options=stanc_options, **kwargs)

    def sample_gq(self, data, **kwargs):
        """
        Samples from the generalized quantile estimation of the compiled Stan model, and print the summary.
        """
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        self.stan_save_dir_gq = os.path.join(self.stan_dir_gq, f"{self.stan_name_gq}_{timestamp}")
        if not os.path.exists(self.stan_save_dir_gq):
            os.makedirs(self.stan_save_dir_gq)
        self.fit_gq = self.model_gq.generate_quantities(data=data,
                                                    previous_fit=self.fit,
                                                    gq_output_dir=self.stan_save_dir_gq,
                                                    **kwargs)
        self.df_gq = self.fit_gq.draws_pd()
        display(self.df_gq)
        self.az_data_gq = self.fit_gq.draws_xr()
        display(self.az_data_gq)
        self.az_data_gq.to_netcdf(os.path.join(self.stan_save_dir_gq, self.stan_name_gq+".nc"))
        copy(self.stan_file_gq, self.stan_save_dir_gq)
        self.clean(gq=True)




# -------------------------- BNB related functions --------------------------

def beta_neg_binomial_rng(r, alpha, beta, size=1, seed=None):
    """
    Generate random samples from a BNB distribution.

    Args:
        r, alpha, beta (float): Parameters of the BNB distribution.
        size (int, optional): Number of samples to generate. Default is 1.
        seed (int, optional): Seed value for random number generator.

    Returns:
        int or ndarray: Random samples from the BNB distribution.
                        If `size` is 1, an integer is returned. Otherwise, an array of integers.
    """
    if seed is not None:
        np.random.seed(seed)
    p = stats.beta.rvs(alpha, beta, size=size)
    # N Number of successes, p probability of success
    return stats.nbinom.rvs(n=r, p=p)

def poi_mle_fit(data):
    """
    Calculate the MLE for the mean (mu) of Poisson distribution given the data.

    Args:
        data (array-like): Observed data points.

    Returns:
        float: MLE of the mean (mu) of Poisson distribution.
    """
    def poisson_log_likelihood(mu, data):
        return -np.sum(stats.poisson.logpmf(data, mu))

    result = minimize(poisson_log_likelihood, [1], args=(data), method='L-BFGS-B')
    return result.x[0]

def nb_mle_fit(data):
    """
    Calculate the MLEs for parameters of the Negative Binomial distribution given the data.

    Args:
        data (array-like): Observed data points.

    Returns:
        tuple: A tuple containing:
               - MLE of r (number of successes until the experiment is stopped).
               - MLE of p (probability of a single success).
    """
    def negative_binomial_log_likelihood(params, data):
        r, log_p = params
        p = np.exp(log_p) / (1 + np.exp(log_p))
        return -np.sum(stats.nbinom.logpmf(data, r, p))

    result = minimize(negative_binomial_log_likelihood, [1, 0], args=(data), bounds=[(0.001, None), (None, None)], method='L-BFGS-B')
    r = result.x[0]
    p = np.exp(result.x[1]) / (1 + np.exp(result.x[1]))
    return r, p

def bnb_mle_fit(data):
    """
    Calculate the MLEs for parameters of the BNB distribution given the data.

    Args:
        data (array-like): Observed data points.

    Returns:
        tuple: A tuple containing:
               - MLE of r (size parameter).
               - MLE of alpha.
               - MLE of beta.
    """
    def beta_negative_binomial_log_likelihood(params, data):
        alpha, beta, log_r = params
        r = np.exp(log_r)
        log_likelihood = (
            betaln(r + data, alpha + beta) - betaln(r, alpha)
            + gammaln(data + beta) - gammaln(data + 1) - gammaln(beta)
        )
        return -np.sum(log_likelihood)

    bounds = [(0.001, None), (0.001, None), (None, None)]
    result = minimize(beta_negative_binomial_log_likelihood, [1, 1, 0], args=(data), bounds=bounds, method='L-BFGS-B')
    alpha_mle, beta_mle, log_r_mle = result.x
    r_mle = np.exp(log_r_mle)
    return r_mle, alpha_mle, beta_mle

def bnb_3_mle_fit(data):
    def beta_negative_binomial_3_log_likelihood(params, data):
        log_mu, sigma, gamma = params
        mu = np.exp(log_mu)
        nu = gamma + np.sqrt(sigma/mu)
        r = (mu*nu) / (sigma)
        alpha = 1 + 1/sigma
        beta = 1/nu
        log_likelihood = (
            betaln(r + data, alpha + beta) - betaln(r, alpha)
            + gammaln(data + beta) - gammaln(data + 1) - gammaln(beta)
        )
        return -np.sum(log_likelihood)

    bounds = [(None, None), (0.001, None), (0.001, None)]
    result = minimize(beta_negative_binomial_3_log_likelihood, [1, 1, 1], args=(data), bounds=bounds, method='L-BFGS-B')
    log_mu_mle, sigma_mle, gamma_mle = result.x
    mu_mle = np.exp(log_mu_mle)
    return mu_mle, sigma_mle, gamma_mle



def beta_neg_binomial_3_pmf(y, mu, sigma, gamma):
    """
    Compute the PMF of the BNB distribution.

    Args:
        y (array-like): Values at which to evaluate the PMF.
        mu, sigma, gamma (float): Parameters of the BNB distribution.

    Returns:
        ndarray: PMF values for the provided `y` based on the BNB distribution.
    """
    nu = gamma + np.sqrt(sigma/mu)
    r = (mu*nu) / (sigma)
    a = 1 + 1/sigma
    b = 1/nu
    lprobs = betaln(r+y,a+b) - betaln(r,a) + gammaln(y+b) - gammaln(y+1) - gammaln(b)
    return np.exp(lprobs)


def trunc_beta_neg_binomial_3_pmf(mu, sigma, gamma, y_max):
    y = np.arange(0, y_max+1, 1)
    nu = gamma + np.sqrt(sigma/mu)
    r = (mu*nu) / (sigma)
    a = 1 + 1/sigma
    b = 1/nu
    lprobs = betaln(r+y,a+b) - betaln(r,a) + gammaln(y+b) - gammaln(y+1) - gammaln(b)
    lprobs = lprobs - logsumexp(lprobs)
    return np.exp(lprobs)


def beta_neg_binomial_3_cdf(y, mu, sigma, gamma):
    """
    Compute the CDF of the BNB distribution.

    Args:
        y (array-like): Values at which to evaluate the CDF.
        mu, sigma, gamma (float): Parameters of the BNB distribution.

    Returns:
        ndarray: CDF values for the provided `y` based on the BNB distribution.
    """
    cdfs = np.zeros(len(y))
    for i, yi in enumerate(y):
        cdfs[i] = np.sum(beta_neg_binomial_3_pmf(np.arange(yi+1), mu, sigma, gamma))
    return cdfs


def beta_neg_binomial_3_rng(mu, sigma, gamma, size=1, seed=None):
    """
    Generate random samples from a BNB distribution.

    Args:
        mu, sigma, gamma (float): Parameters of the BNB distribution.
        size (int, optional): Number of samples to generate. Default is 1.
        seed (int, optional): Seed value for random number generator.

    Returns:
        int or ndarray: Random samples from the BNB distribution.
                        If `size` is 1, an integer is returned. Otherwise, an array of integers.
    """
    if seed is not None:
        np.random.seed(seed)
    nu = gamma + np.sqrt(sigma/mu)
    r = (mu*nu) / (sigma)
    a = 1 + 1/sigma
    b = 1/nu
    p = stats.beta.rvs(a, b, size=size)
    return stats.nbinom.rvs(n=r, p=p)

