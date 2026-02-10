
SEED = 1234
PREFIX = 'bnb_3_tgpwl1_q1'

DERIVED_DIR = "derived_ext_nolimit"
MODEL = "bnb_3_tgpwl1_55.stan"
REPEATS = 30
INCLUDE_BETA_R = 0
GPU = True
RESAMPLE = False

from pathlib import Path
args = {}
args['seed'] = 1234
args['main'] = Path('C:/')/Path(__file__)
args['cwd'] = args['main'].parent.parent.resolve()
args['stan_dir'] = args['main'].parent / 'bnb'
args['derived_dir'] = args['cwd'] / "data" / DERIVED_DIR #!
args['stanc_args'] = {"include-paths": [str(args['cwd'] / 'src')]}
args['hpp'] = args['cwd'] / 'src' / 'cpp' / 'bnb.hpp'

import sys
sys.path.append(str(args['cwd'] / 'src' / 'python'))
from impo import *

df = pd.read_csv(args['derived_dir'] / 'df_full.csv')
df_parts = pd.read_csv(args['derived_dir'] / 'dpart.csv')
df_parts =  df_parts[['id','wave','pt_region']]
df = pd.merge(df, df_parts, on=['id','wave'], how='outer')
del df_parts

wave_group_levels = ["1-2", "3-12", "13-20", "21-25", "26-33"]
df['wave_grp'] = pd.Categorical(df['wave_grp'], categories=wave_group_levels, ordered=True)

# geo data
with open(args['cwd'] / 'geo/county_grp_mapping.json', 'r', encoding='utf-8') as f:
    county_grp_mapping = json.load(f)

df['county_grp'] = df['pt_region'].map(county_grp_mapping)
df['county_grp'] = df['county_grp'].astype(int)
df['county_grp'].describe()

df_county = pd.read_csv(args['cwd'] / 'geo/county-mapping.csv')
df_county = df_county.dropna(subset=['pt_region'])
df_county.loc[:,'county_grp'] = df_county['pt_region'].map(county_grp_mapping)
county_w = df_county.groupby(['county_grp'])['Population'].agg('sum').transform(lambda x: x / x.sum()).values

df_rn = df.loc[df['rp_nb'] <= REPEATS,] #!
col_selected = ['wave', 'wave_grp', 'nhh_nct', 'pt_sex', 'pt_age', 'county_grp', 'rp_nb', ]

max_value = df_rn.loc[(df_rn['wave_grp'] == "13-20") & (df_rn['nhh_nct'] <= 2000), 'nhh_nct'].max()
df_rn.loc[(df_rn['wave_grp'] == "13-20") & (df_rn['nhh_nct'] > 2000), 'nhh_nct'] = max_value

data = df_rn[col_selected].copy()
wave_group_mapping = { '1-2':1, '3-12':2, '13-20':3, '21-25':4, '26-33':5, }
data.loc[:, 'wave_grp_int'] = data['wave_grp'].map(wave_group_mapping)
data['repeat'] = data['rp_nb'].apply(lambda x: 1 if x >= 2 else 0)
def standardize_1d_array(x):
    return (x - np.mean(x)) / np.std(x)


# population weight
df_pop = pd.read_csv(os.path.join(args['cwd']/"data"/"population"/"germany-population-2021.csv"))
df_pop = df_pop[df_pop['age']<=85]
df_pop_w = df_pop.copy()
df_pop_w = df_pop_w.rename(columns={'age': 'age', 'gender': 'sex'})
df_pop_w['sex_age'] = df_pop_w['sex'].str[0] +' '+ df_pop_w['age'].astype(str)
df_pop_w['weight'] = df_pop_w['pop'] / df_pop_w['pop'].sum()
df_pop_w = df_pop_w.drop(columns=['sex', 'age', 'pop'])
# extract male and female
df_pop_g = df_pop.pivot(index="age", columns="gender", values="pop").reset_index()
df_pop_g.columns.name = None
df_pop_g['female_w'] = df_pop_g['Female'] / df_pop_g['Female'].sum()
df_pop_g['male_w'] = df_pop_g['Male'] / df_pop_g['Male'].sum()

y_max_vec = data.groupby(['wave_grp'])['nhh_nct'].max().values

print(f"Sample size {colored(len(data), 'yellow')}")
print(f"Running {colored(MODEL, 'yellow')} model")
print(f"{os.path.dirname(args['derived_dir'])}/{colored(os.path.basename(args['derived_dir']), 'yellow')}")
print(f"Repeats included: {colored(REPEATS, 'yellow')}")
print(f"Including beta_r: {colored(INCLUDE_BETA_R, 'yellow')}")
print(f"GPU: {colored(GPU, 'yellow')}")
print(data.groupby(['wave_grp'])['nhh_nct'].describe())


stan_data_0 = {
    "N": len(data),
    "A": data['pt_age'].nunique(),
    "G": 2,
    "W": 5,
    "R": 2,
    "GEO": 3,
    "y": data['nhh_nct'].values,
    "age": data['pt_age'] + 1,
    "gender": data['pt_sex'].map({'Female':0, 'Male':1}) + 1,
    "wave": data['wave_grp_int'],
    "rep": data['repeat'].values + 1,
    "county": data['county_grp'].values,
    "age_std": standardize_1d_array(np.linspace(0,85,86)),
    "age_bounds": [[0,19], [20,44], [45,64], [65,85]],
    "C1": 1.5,
    "M1": 30,
    "weight": df_pop_w['weight'].values,
    "weight_g": df_pop_g[["male_w","female_w"]].values,
    "weight_geo": county_w,
    "y_max_vec": y_max_vec,
    "include_beta_r" : INCLUDE_BETA_R,
}



if GPU:
    from utils import set_cuda_visible_device
    set_cuda_visible_device()
    CUDA_HOME = os.environ.get("CUDA_HOME", f"{os.path.expanduser('~')}/.local/cuda")
    GPU_LIKELIHOOD = "beta_neg_binomial_3_lpmf"
    args['src'] = args['cwd'] / 'src'
    args['cpp_options'] = {"LDFLAGS": str(args['src'])+f"/cpp/bnb/{GPU_LIKELIHOOD}.o -L{CUDA_HOME}/lib64 -lcudart"}

    import subprocess
    command = [f"{CUDA_HOME}/bin/nvcc", "--allow-unsupported-compiler", "-arch=sm_90", "-O3", "-lineinfo", 
               "-c", str(args['src'])+f"/cpp/bnb/{GPU_LIKELIHOOD}.cu", "-o", str(args['src'])+f"/cpp/bnb/{GPU_LIKELIHOOD}.o"]
    result = subprocess.run(command, capture_output=True, text=True)
    print("stdout:", result.stdout)
    print("stderr:", result.stderr)



bnb_hsgp = stan_model(args['stan_dir'] / MODEL, args['main'])
bnb_hsgp.compile(user_header=args['hpp'], 
                 stanc_options=args['stanc_args'].copy(),
                 cpp_options=args['cpp_options'].copy() if GPU else None,
                 force_compile=True
                 )
bnb_hsgp.sample(stan_data_0, 
                 **{"chains": 4, "iter_warmup": 1000, "iter_sampling": 1000, 
                    "show_console": True, "seed": args['seed'], "refresh": 20,
                    })
bnb_hsgp.diagnose()
bnb_hsgp.save()










