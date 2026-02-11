import os, sys, gc, signal, psutil
import logging
import multiprocess as mp
mp.set_start_method('spawn', force=True) #!
from datetime import datetime
from pathlib import Path
from termcolor import colored

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"]      = "1"
os.environ["MKL_NUM_THREADS"]      = "1"

import numpy as np
import pandas as pd
import networkx as nx
import igraph as ig

import sciris as sc
os.environ['COVASIM_VERBOSE'] = '0'
import covasim as cv
import covasim.utils as cvu
cv.options(jupyter=False)


args = {}
args['cwd'] = Path(__file__).resolve().parent.parent

# Init logging
logfile = args['cwd'] / 'covasim/logfile.log'
logger = logging.getLogger()
logger.handlers.clear()
logger.setLevel(logging.INFO)
# File handler
file_handler = logging.FileHandler(str(logfile), mode='a', encoding='utf-8', delay=False)
file_handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
logger.addHandler(file_handler)
# Console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
console_handler.setLevel(logging.WARNING) # stop DEBUG messages from showing in console
logger.addHandler(console_handler)

from src.covasim_utils import change_contact, target_removal, plausible_target_removal
from src.covasim_utils import make_contact_df, get_degree_seq, calculate_threshold_emp, get_attack_rate, solve_final_size, if_threshold_death
from src.covasim_utils import make_bubble_1_plus_1, make_bubble_1_plus_n, make_bubble_half_2_bubble

CPUS = 150
SEED = 1000
total_N = 837_00_000
SCALE = 25
N = int(total_N / SCALE) 
start_day = '2020-02-01'
end_day   = '2020-09-01'


N_SIMS = 300
VARIANTS = ['original', 'omicron', 'H3N2']
INTERVENTIONS = ['none', 'target_5', 'school', 'lockdown', 'lockdown_school', 'lockdown_school_bubble_1_plus_1', 'lockdown_school_bubble_1_plus_n', 'test_num', 'test_num_contact_trace']
# INTERVENTIONS = ['poisson']



# Daily COVID-19 tests per 1,000 people (7-day smoothed)
# https://ourworldindata.org/grapher/daily-tests-per-thousand-people-smoothed-7-day?tab=line&country=~DEU&mapSelect=~DEU
test_dt = pd.read_csv(args['cwd']/'covasim/data/daily-tests-per-thousand-people-smoothed-7-day.csv')
test_dt.rename({'Day':'date', 'Daily COVID-19 tests per 1,000 people (7-day smoothed)':'new_tests'}, axis=1, inplace=True)
test_dt = test_dt[['date', 'new_tests']]
test_dt['date'] = pd.to_datetime(test_dt['date'])
test_dt.set_index('date', inplace=True)
test_dt = test_dt['new_tests']
test_dt = test_dt.loc[start_day:end_day]
test_dt = (total_N/1000) * test_dt
test_dt = test_dt / SCALE  # scale down the tests accordingly



def create_sim(pathogen, intervention, seed, dry_run=False):

    # original: asym2rec=8.0,inf2sym=1.1;  8.0*0.75 + 9.1*0.25=8.275
    # omicron:  asym2rec=7.0,inf2sym=0.7;  7.0*0.75 + 7.7*0.25=7.175
    # H3N2:     asym2rec=5.0,inf2sym=0.5;  5.0*0.90 + 6.0*0.10=5.1

    beta_original = 2.5 / 8.275
    beta_omicron = 9.5 / 7.175
    beta_H3N2 = 1.5 / 5.1

    variants = sc.objdict(
        original = dict(
            rel_symp_prob = 1.0,
            rel_severe_prob = 1.0,
            rel_crit_prob = 1.0,
            rel_death_prob = 1.0,
            asymp_factor = 1.0,
            beta_layer = dict(h=3.0, s=0.6, w=0.0, c=0.6),
        ),
        omicron = dict(
            rel_symp_prob = 1.0,
            rel_severe_prob = 0.5,
            rel_crit_prob = 0.6,
            rel_death_prob = 1.0,
            asymp_factor = 1.0,
            beta_layer = dict(h=3.0, s=0.6, w=0.0, c=0.6),
        ),
        H3N2 = dict(
            rel_symp_prob = 1.0,
            rel_severe_prob = 1.0,
            rel_crit_prob = 1.0,
            rel_death_prob = 1.0,
            asymp_factor = 0.57,
            beta_layer = dict(h=3.0, s=2.0, w=0.0, c=0.2),
        ),
    )

    pars = sc.objdict(
        start_day = start_day,
        end_day   = end_day if intervention not in ['poisson'] else '2021-01-01',
        rand_seed = seed,

        pop_size=N,
        pop_type = 'hybrid',
        location = 'Germany',
        contacts = {'s':11.41, 'w':0, 'c':0}, # 'h' is defined by Germany avg HH size

        # pop_scale=100,
        # rescale = False,
        # rescale_factor=1.1,

        pop_infected=int(N*0.001),
        
        # make test contact_trace align with other interventions
        quar_factor = dict(h=1.0, s=0.0, w=0.0, c=0.0),
        iso_factor  = dict(h=1.0, s=0.0, w=0.0, c=0.0),

        use_waning=False, # lifelong perfect immunity
    )

    # Merge the variant-specific parameters into pars
    pars.update(variants[pathogen])

    sim = cv.Sim(
        pars=pars,
        label = intervention,
        prog_by_age = True,
        verbose = 0,
        analyzers=cv.age_histogram()
        )

    if pathogen == 'omicron':
        sim['dur']['exp2inf']  = dict(dist='lognormal_int', par1=3.1, par2=1.0)
        sim['dur']['inf2sym']  = dict(dist='lognormal_int', par1=0.7, par2=0.5)
        sim['dur']['sym2sev']  = dict(dist='lognormal_int', par1=3.0, par2=2.0)
        sim['dur']['sev2crit'] = dict(dist='lognormal_int', par1=1.5, par2=2.0)

        sim['dur']['asym2rec'] = dict(dist='lognormal_int', par1=7.0, par2=2.0)
        sim['dur']['mild2rec'] = dict(dist='lognormal_int', par1=6.9, par2=1.5)
        sim['dur']['sev2rec']  = dict(dist='lognormal_int', par1=6.0, par2=2.0)
        sim['dur']['crit2rec'] = dict(dist='lognormal_int', par1=5.0, par2=3.0)
        sim['dur']['crit2die'] = dict(dist='lognormal_int', par1=10.7, par2=4.8)
    
    if pathogen == 'H3N2':
        sim['dur']['exp2inf']  = dict(dist='lognormal_int', par1=1.0, par2=0.5)
        sim['dur']['inf2sym']  = dict(dist='lognormal_int', par1=1.0, par2=0.5)
        sim['dur']['sym2sev']  = dict(dist='lognormal_int', par1=3.0, par2=2.0)
        sim['dur']['sev2crit'] = dict(dist='lognormal_int', par1=2.0, par2=1.5)

        sim['dur']['asym2rec'] = dict(dist='lognormal_int', par1=5.0, par2=2.0)
        sim['dur']['mild2rec'] = dict(dist='lognormal_int', par1=5.0, par2=2.0)
        sim['dur']['sev2rec']  = dict(dist='lognormal_int', par1=8.0, par2=3.0)
        sim['dur']['crit2rec'] = dict(dist='lognormal_int', par1=8.0, par2=4.0)
        sim['dur']['crit2die'] = dict(dist='lognormal_int', par1=7.0, par2=4.0)

        sim['viral_dist'] = dict(frac_time=0.2, load_ratio=3, high_cap=3)

        sim['prognoses']['age_cutoffs']  = np.array([ 0,      10,     20,     30,     40,     50,     60,     70,     80,     90])         # default
        sim['prognoses']['sus_ORs']      = np.array([ 2.00,   1.50,   1.00,   1.00,   1.00,   1.00,   1.00,   0.80,   0.80,   0.80])
        sim['prognoses']['symp_probs']   = np.array([ 0.55,   0.60,   0.65,   0.70,   0.70,   0.75,   0.80,   0.85,   0.90,   0.90])       # P(symptomatic | infected)
        sim['prognoses']['severe_probs'] = np.array([0.0020, 0.0010, 0.0020, 0.0050, 0.0080, 0.0145, 0.0275, 0.0700, 0.1167, 0.2140])      # P(severe | symptomatic)
        sim['prognoses']['crit_probs']   = np.array([ 0.17,   0.17,   0.17,   0.17,   0.17,   0.17,   0.17,   0.17,   0.17,   0.17])       # P(critical | severe)
        death_given_symp                 = np.array([ 0.002 , 0.001 , 0.002 , 0.005 , 0.008 , 0.029 , 0.11 ,  0.49 ,  1.40 ,  1.40])*0.01  # P(death | symptomatic)
        # P(death|critical) = P(death|symp) / ( P(severe|symp) * P(critical|severe) )
        sim['prognoses']['death_probs'] = death_given_symp / (sim['prognoses']['severe_probs'] * sim['prognoses']['crit_probs'])           # P(death | critical)

    sim.initialize()

    df_s = sim.people.contacts['s']
    unique_students = np.unique(np.hstack((df_s['p1'],df_s['p2'])))
    adults = np.setdiff1d(sim.people.uid, unique_students)
    
    afterwards_c_df = make_contact_df((2.55,1.63,2.68), adults, seed=seed, y_max=1000) #"afterwards_scalefree"
    gc.collect()
    
    # all = np.hstack((lockdown_c_df['p1'], lockdown_c_df['p2']))
    # print(np.all(np.isin(all, adults)))

    threshold_death = 500 / SCALE

    def add_lockdown_and_school_interventions(sim, pathogen, threshold_death, seed, adults, plot_args):
        lockdown_c_df = make_contact_df((1.33,0.77,0.76), adults, seed=seed, y_max=1000) #"1stlockdown_scalefree"
        gc.collect()
        lockdown_intervention = change_contact(day=if_threshold_death, contact_df=lockdown_c_df, layer='c', variant=pathogen, threshold=threshold_death, **plot_args) # only among adults
        lockdown_intervention.initialize(sim)
        sim['interventions'] += [lockdown_intervention]

        school_beta = cv.change_beta(days=if_threshold_death, changes=[0.0], layers='s', **plot_args)
        school_beta.initialize(sim)
        school_beta.variant = pathogen
        school_beta.threshold = threshold_death
        sim['interventions'] += [school_beta]

    def add_lockdown_intervention(sim, pathogen, threshold_death, seed, adults, plot_args):
        lockdown_c_df = make_contact_df((1.33,0.77,0.76), adults, seed=seed, y_max=1000) #"1stlockdown_scalefree"
        gc.collect()
        lockdown_intervention = change_contact(day=if_threshold_death, contact_df=lockdown_c_df, layer='c', variant=pathogen, threshold=threshold_death, **plot_args) # only among adults
        lockdown_intervention.initialize(sim)
        sim['interventions'] += [lockdown_intervention]

    plot_args = dict(do_plot=False)
    match intervention:
        case 'none' | 'poisson':
            pass
        case 'target_1':
            target_intervention = target_removal(day=if_threshold_death, target_percent='1%', variant=pathogen, threshold=threshold_death, **plot_args)
            target_intervention.initialize(sim)
            sim['interventions'] += [target_intervention]
        case 'target_5':
            target_intervention = target_removal(day=if_threshold_death, target_percent='5%', variant=pathogen, threshold=threshold_death, **plot_args)
            target_intervention.initialize(sim)
            sim['interventions'] += [target_intervention]
        case 'target_10':
            target_intervention = target_removal(day=if_threshold_death, target_percent='10%', variant=pathogen, threshold=threshold_death, **plot_args)
            target_intervention.initialize(sim)
            sim['interventions'] += [target_intervention]
        case 'target_20':
            target_intervention = target_removal(day=if_threshold_death, target_percent='20%', variant=pathogen, threshold=threshold_death, **plot_args)
            target_intervention.initialize(sim)
            sim['interventions'] += [target_intervention]
        case 'lockdown':
            add_lockdown_intervention(sim, pathogen, threshold_death, seed, adults, plot_args)
        case 'school':
            school_beta = cv.change_beta(days=if_threshold_death, changes=[0.0], layers='s', **plot_args)
            school_beta.initialize(sim)
            school_beta.variant = pathogen
            school_beta.threshold = threshold_death
            sim['interventions'] += [school_beta]
        case 'lockdown_school':
            add_lockdown_and_school_interventions(sim, pathogen, threshold_death, seed, adults, plot_args)
        case 'lockdown_school_bubble_1_plus_1':
            add_lockdown_and_school_interventions(sim, pathogen, threshold_death, seed, adults, plot_args)
            bubble_2plus_h_df = make_bubble_1_plus_1(sim.people.contacts['h'].to_df(), seed=seed, people_uid=sim.people.uid)
            bubble_intervention = change_contact(day=if_threshold_death, contact_df=bubble_2plus_h_df, layer='h', variant=pathogen, threshold=threshold_death, **plot_args)
            bubble_intervention.initialize(sim)
            sim['interventions'] += [bubble_intervention]
        case 'lockdown_school_bubble_1_plus_n':
            add_lockdown_and_school_interventions(sim, pathogen, threshold_death, seed, adults, plot_args)
            bubble_2plus_h_df = make_bubble_1_plus_n(sim.people.contacts['h'].to_df(), seed=seed, people_uid=sim.people.uid)
            bubble_intervention = change_contact(day=if_threshold_death, contact_df=bubble_2plus_h_df, layer='h', variant=pathogen, threshold=threshold_death, **plot_args)
            bubble_intervention.initialize(sim)
            sim['interventions'] += [bubble_intervention]
        case 'test_num':
            # 97% sensitivity from https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7177629/
            test_kwargs = dict(daily_tests=test_dt, test_delay=1, sensitivity=0.97)
            test_intervention = cv.test_num(**test_kwargs, label='test_num', do_plot=False)
            test_intervention.initialize(sim)
            sim['interventions'] += [test_intervention]
        case 'test_num_contact_trace':
            test_kwargs = dict(daily_tests=test_dt, test_delay=1, sensitivity=0.97)
            test_intervention = cv.test_num(**test_kwargs, label='test_num', do_plot=False)
            test_intervention.initialize(sim)
            sim['interventions'] += [test_intervention]
            ct = cv.contact_tracing(trace_probs=dict(h=1.0, s=0.5, w=0.3, c=0.3), do_plot=False)
            ct.initialize(sim)
            sim['interventions'] += [ct]
        case _:
            raise ValueError(f"Unknown intervention type: {intervention}")


    # Define contacts
    # make sure to delete work and community contacts
    sim.people.contacts['w'] = sim.people.contacts['w'].from_df(sim.people.contacts['w'].to_df().iloc[0:0])
    sim.people.contacts['c'] = sim.people.contacts['c'].from_df(sim.people.contacts['c'].to_df().iloc[0:0])

    if intervention == 'poisson':
        # delete school contacts
        sim.people.contacts['s'] = sim.people.contacts['s'].from_df(sim.people.contacts['s'].to_df().iloc[0:0])
        # define poisson community contacts for everyone
        afterwards_c_poisson_df = make_contact_df((2.5,), N, seed=seed, y_max=1000) #"afterwards_poisson"
        gc.collect()
        sim.people.contacts['c'].from_df(afterwards_c_poisson_df)
    else:
        # define community contacts
        sim.people.contacts['c'].from_df(afterwards_c_df)

    # Define beta
    match pathogen:
        case 'original':
            sim['beta'] = calculate_threshold_emp(get_degree_seq(sim)) * beta_original
        case 'omicron':
            sim['beta'] = calculate_threshold_emp(get_degree_seq(sim)) * beta_omicron
        case 'H3N2':
            sim['beta'] = calculate_threshold_emp(get_degree_seq(sim)) * beta_H3N2
        case _:
            raise ValueError(f"Unknown variant: {pathogen}.")

    logger.info(f"PID {os.getpid()} memory: {psutil.Process(os.getpid()).memory_info().rss/1024**3:.2f} GB, seed: {seed}, variant: {pathogen}, intervention: {intervention}")

    if not dry_run:
        sim.run()
        sim.shrink()
        gc.collect()

    logger.info(f"PID {os.getpid()} memory after run: {psutil.Process(os.getpid()).memory_info().rss/1024**3:.2f} GB, seed: {seed}, variant: {pathogen}, intervention: {intervention}")
    return sim




def run_variant(Variant, Interventions, Pool, N_sims, Seed, Cpus):
    logger.warning(f"Running simulation with variant: {Variant}")
    msims = []
    for interv in Interventions:
        T = sc.timer(verbose=False)
        logger.warning(f'Preparing {interv} simulation...')
        parallel_pars = dict(
            pathogen=[Variant]*N_sims,
            intervention=[interv]*N_sims,
            seed=list(range(Seed, Seed+N_sims)),
        )
        sims = sc.parallelize(create_sim, iterkwargs=parallel_pars, ncpus=Cpus, parallelizer=Pool.map)
        T.tt()
        logger.warning(f"Did {interv} simulation time: {round(T.timings[0],2)}s")

        msim = cv.MultiSim(sims)
        msim.reduce(quantiles=[0.025,0.975], use_mean=False) #changed source code to get q=[0.025, 0.25, 0.5, 0.75, 0.975]
        
        reduced_copy = sc.dcp(msim.base_sim) 
        msim_reduced = cv.MultiSim(reduced_copy)
        msims.append(msim_reduced)
        msim.sims = None 
        msim.base_sim = None
        del sims, msim; gc.collect()

    merged = cv.MultiSim.merge(msims, base=True)
    merged.label = Variant
    logger.warning(merged.summarize())
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_name = f"covasim/output/{Variant}_{timestamp}"

    merged.plot(to_plot=['cum_infections', 'new_infections', 'cum_deaths', 'r_eff'],
                max_sims=12, figsize=(9,12), dpi=500, do_save=True, do_show=False, fig_path=f'{output_name}.png')
    merged.plot(to_plot=['cum_infections', 'new_infections', 'cum_deaths', 'new_deaths', 'r_eff', 'n_susceptible'], 
                max_sims=12, figsize=(13,12), dpi=500, do_save=True, do_show=False, fig_path=f'{output_name}_full.png')
    merged.save(filename=f"{output_name}.msim", keep_people=False)
    logger.warning(f"Simulation with variant {Variant} completed and saved to {output_name}.msim")



if __name__ == '__main__':
    POOL = mp.Pool(processes=CPUS, maxtasksperchild=1) # reuse the same pool for all simulations

    if logfile.exists(): 
        with open(logfile, 'w', encoding='utf-8') as f:
            pass

    info_lines = [
        f"{colored('CPUS', 'cyan')}: {colored(CPUS, 'yellow')}; {colored('N_SIMS', 'cyan')}: {colored(N_SIMS, 'yellow')}",
        f"{colored('SCALE', 'cyan')}: {colored(SCALE, 'yellow')}; {colored('Sim N', 'cyan')}: {colored(N, 'yellow')}; {colored('TOTAL_N', 'cyan')}: {colored(total_N, 'yellow')}",
        f"{colored('Start', 'cyan')}: {colored(start_day, 'yellow')}; {colored('End', 'cyan')}: {colored(end_day, 'yellow')}",
        f"{colored('VARIANTS', 'cyan')}: {colored(VARIANTS, 'yellow')}",
        f"{colored('INTERVENTIONS', 'cyan')}: {colored(INTERVENTIONS, 'yellow')}",
    ]
    for line in info_lines:
        logger.warning(line)

    for variant in VARIANTS:
        run_variant(Variant=variant, Interventions=INTERVENTIONS, Pool=POOL, N_sims=N_SIMS, Seed=SEED, Cpus=CPUS)
        gc.collect()

    POOL.close()   
    POOL.join()    


