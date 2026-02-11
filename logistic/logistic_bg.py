

TAIL = 20
P0 = 1
DERIVED_DIR = "derived_ext_nolimit"
MODEL = "bernoulli_rhsAQZ_20_1.stan"
REPEATS = 30


from pathlib import Path
args = {}
args['seed'] = 1234
args['main'] = Path('C:/')/Path(__file__)
args['cwd'] = args['main'].parent.parent.resolve()
args['stan_dir'] = args['main'].parent / 'logistic'
args['derived_dir'] = args['cwd'] / "data" / DERIVED_DIR #!
args['output_dir'] = args['cwd'] / "data" / 'output'
args['stanc_args'] = {"include-paths": [str(args['cwd'] / 'src')]}
args['hpp'] = args['cwd'] / 'src' / 'cpp' / 'bnb.hpp'

import sys
sys.path.append(str(args['cwd'] / 'src' / 'python'))
from impo import *

df = pd.read_csv(args['derived_dir'] / 'df_full.csv')
df_part = pd.read_csv(args['derived_dir'] / 'dpart.csv')
df = pd.merge(df, df_part[['id','wave','pt_region']], on=['id','wave'], how='outer')

wave_group_levels = ["1-2", "3-12", "13-20", "21-25", "26-33"]
df['wave_grp'] = pd.Categorical(df['wave_grp'], categories=wave_group_levels, ordered=True)

# geo data
df_county = pd.read_csv(args['cwd'] / 'geo/county-mapping-merge16.csv')
mapping = {
    'predominantly rural': 1,
    'intermediate': 2,
    'predominantly urban': 3,
}
df_county['county_grp'] = df_county['NUTS_type'].map(mapping)
df = df.merge(df_county[['pt_region','county_grp']], on=['pt_region'], how='left')
del df_county



regressors_in_df = [
    'wave', 'id', 'wave_grp', 'nhh_nct','date', 'pt_sex', 'pt_age_grp', 'rp_nb', 'county_grp'
]
df_tmp1 = df[regressors_in_df].copy()

# Day of week
df_tmp1['day_of_week'] = pd.to_datetime(df_tmp1['date']).dt.dayofweek
df_tmp1['weekend'] = df_tmp1['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

# Age group
df_tmp1['pt_age_grp'].value_counts(dropna=False)
# merge <1 to 1-4 and rename 1-4 to 0-4
df_tmp1['pt_age_grp'] = df_tmp1['pt_age_grp'].replace('1-4', '0-4')
df_tmp1['pt_age_grp'] = df_tmp1['pt_age_grp'].replace('<1', '0-4')
# merge 85+ to 80-84 and rename 80-84 to 80-85
df_tmp1['pt_age_grp'] = df_tmp1['pt_age_grp'].replace('85+', '80-85')
df_tmp1['pt_age_grp'] = df_tmp1['pt_age_grp'].replace('80-84', '80-85')

# sex
df_tmp1['pt_sex'].value_counts(dropna=False)

# urban-rurel type
df_tmp1['county_grp'].value_counts(dropna=False)



regressors_in_df_part = [
    'hh_size_inc', 'pt_job', 'pt_ses', 'pt_symp', 'pt_vaccinated', 'pt_mask', 'cor_ser_ill', 'prob_catch_cor', 'gov_advice'
]
df_tmp2 = df_part[['wave','id']+regressors_in_df_part].copy()
for var in regressors_in_df_part:
    pass
    # print(df_tmp2[var].value_counts(dropna=False),'\n')

# Employment
df_tmp2['pt_job'].value_counts(dropna=False)

# Household size
# merge all values >5 to 5 and rename 5 to 5+
df_tmp2['hh_size_inc'].value_counts(dropna=False)
df_tmp2['hh_size_inc'] = df_tmp2['hh_size_inc'].apply(lambda x: 5 if x > 5 else x)
df_tmp2['hh_size_inc'] = df_tmp2['hh_size_inc'].replace(5, '5+')

# COVID-like Symptoms
df_tmp2['pt_symp'].value_counts(dropna=False)

# mask
df_tmp2['pt_mask'].value_counts(dropna=False)

# attitude
# cor_ser_ill,prob_catch_cor,gov_advice,composed
df_tmp2.isna().sum()


# -------------------------- predicted 80/20 threshold --------------------------


nhh_nct_threshold_02 = {
    '1-2': 3,
    '3-12': 4,
    '13-20': 2,
    '21-25': 3,
    '26-33': 3,
}

nhh_nct_threshold_01 = {
    '1-2': 4,
    '3-12': 7,
    '13-20': 4,
    '21-25': 5,
    '26-33': 6,
}

nhh_nct_threshold_005 = {
    '1-2': 7,
    '3-12': 12,
    '13-20': 7,
    '21-25': 10,
    '26-33': 11,
}


df_thresholds = pd.DataFrame({
    'wave_grp': list(nhh_nct_threshold_02.keys()),
    '20%': list(nhh_nct_threshold_02.values()),
    '10%': list(nhh_nct_threshold_01.values()),
    '5%': list(nhh_nct_threshold_005.values())
})




fig = make_subplots(
    rows=1, 
    cols=3,
    subplot_titles=("Upper 20%", "Upper 10%", "Upper 5%"),
    shared_yaxes=True,
    horizontal_spacing=0.05,
)

# Add the first plot (bar chart with thresholds)
for i, threshold_type in enumerate(['20%', '10%', '5%']):
    melted_df = df_thresholds.melt(id_vars='wave_grp', var_name='threshold_type', value_name='threshold_value')
    subset = melted_df[melted_df['threshold_type'] == threshold_type]
    
    for j, wave_grp in enumerate(wave_group_levels):
        subset2 = subset.loc[subset['wave_grp'] == wave_grp, ]
        fig.add_trace(
            go.Bar(
                x=subset2['wave_grp'],
                y=subset2['threshold_value'],
                name=threshold_type,
                legendgroup=threshold_type,
                marker_color=color_palette[j],
                showlegend=False,
            ),
            row=1, col=i+1
        )


# Update layout
fig.update_layout(
    barmode='group',
    width=1000,
    height=410,
)

fig.update_xaxes(
    title_text="Survey wave",
    title_standoff=9,
    row=1, col=2
)
fig.update_yaxes(
    title_text="Corresponding quantile of<br># contacts outside the household",
    title_standoff=9,
    row=1, col=1
)

fig.update_annotations(font_size=15)
# fig.show()
# fig.write_image('thresholds.pdf')




# -------------------------- fit model --------------------------

col_selected = [
    'wave','id', 'wave_grp','nhh_nct', 'pt_sex', 'pt_age_grp', 'rp_nb', 'weekend', 'hh_size_inc', 'pt_job', 'pt_symp', 'pt_mask', # 'pt_vaccinated', 'pt_ses', 'county_grp'
]

col_selected += ['cor_ser_ill', 'prob_catch_cor', 'gov_advice']
df_tmp = pd.merge(df_tmp1, df_tmp2, on=['wave','id'], how='outer')
data = df_tmp[col_selected].copy()


data = data.loc[data['rp_nb'] <= REPEATS,] #!



# dependent variable
if TAIL == 20:
    data['tail'] = data.apply(lambda row: 1 if row['nhh_nct'] >= nhh_nct_threshold_02[row['wave_grp']] else 0, axis=1) 
elif TAIL == 10:
    data['tail'] = data.apply(lambda row: 1 if row['nhh_nct'] >= nhh_nct_threshold_01[row['wave_grp']] else 0, axis=1)
elif TAIL == 5:
    data['tail'] = data.apply(lambda row: 1 if row['nhh_nct'] >= nhh_nct_threshold_005[row['wave_grp']] else 0, axis=1)


# control variables
sex = pd.get_dummies(data['pt_sex'], dtype=int)

age_group_levels = ['0-4', '5-9', '10-14', '15-19', '20-24', '25-34', '35-44', '45-54', '55-64', '65-69', '70-74', '75-79', '80-85']
data['pt_age_grp'] = pd.Categorical(data['pt_age_grp'], categories=age_group_levels, ordered=True)
age_grp = pd.get_dummies(data['pt_age_grp'], dtype=int)


data['hh_size_inc'] = data['hh_size_inc'].apply(lambda x: f'HH Size {x}')
hh_size = pd.get_dummies(data['hh_size_inc'], dtype=int)

data['repeat'] = data['rp_nb'].apply(lambda x: 'Repeat' if x >= 2 else 'Non-repeat')
# repeat = pd.get_dummies(data['repeat'], dtype=int)[['Repeat']]
repeat = pd.get_dummies(data['repeat'], dtype=int)


# interested variables
data['weekend'] = data['weekend'].map({0: 'Weekday', 1: 'Weekend'})
weekend = pd.get_dummies(data['weekend'], dtype=int)

# data['county_grp'] = data['county_grp'].map({1: 'Rural', 2: 'Intermediate', 3: 'Urban'})
# county_grp = pd.get_dummies(data['county_grp'], dtype=int)


data['pt_job'] = data['pt_job'].map({
    'Employed full-time (34 hours or more)': 'Employed full-time',
    'Employed part-time (less than 34 hours)': 'Employed part-time',
    'Full-time parent, homemaker': 'Full-time parent',
    'Retired': 'Retired',
    'Self employed': 'Self-employed',
    'Unemployed but looking for a job': 'Unemployed, seeking',
    'Unemployed and not looking for a job': 'Unemployed, not seeking',
    'Student/Pupil': 'Student (15+)',
    'Long-term sick or disabled': 'Long-term sick or disabled',
    np.nan: np.nan
})
job = pd.get_dummies(data['pt_job'], dtype=int)
job.loc[job.sum(axis=1) == 0, ].shape[0] == data['pt_job'].isna().sum() #check

data['pt_symp'] = data['pt_symp'].map({1:'Symptomatic', 0:'Asymptomatic'})
symp = pd.get_dummies(data['pt_symp'], dtype=int)

data['pt_mask'] = data['pt_mask'].map({1:'With mask', 0:'Without mask'})
mask = pd.get_dummies(data['pt_mask'], dtype=int)







data['cor_ser_ill'] = data['cor_ser_ill'].replace({-2: -1, 2: 1})
data['cor_ser_ill'] = pd.Categorical(data['cor_ser_ill'], categories=[-1, 0, 1], ordered=True)
# data['cor_ser_ill'] = data['cor_ser_ill'].map({1: 'cor_ser_ill Agree', 0: 'cor_ser_ill Neutral', -1: 'cor_ser_ill Disagree'})
data['cor_ser_ill'] = data['cor_ser_ill'].map({1: 'Concern about severity', 0: 'Neutral on severity', -1: 'Low concern about severity'})
cor_ser_ill = pd.get_dummies(data['cor_ser_ill'], dtype=int)

data['prob_catch_cor'] = data['prob_catch_cor'].replace({-2: -1, 2: 1})
data['prob_catch_cor'] = pd.Categorical(data['prob_catch_cor'], categories=[-1, 0, 1], ordered=True)
# data['prob_catch_cor'] = data['prob_catch_cor'].map({1: 'prob_catch_cor Agree', 0: 'prob_catch_cor Neutral', -1: 'prob_catch_cor Disagree'})
data['prob_catch_cor'] = data['prob_catch_cor'].map({1: 'High infection possibility', 0: 'Neutral on possibility', -1: 'Low infection possibility'})
prob_catch_cor = pd.get_dummies(data['prob_catch_cor'], dtype=int)

data['gov_advice'] = data['gov_advice'].replace({-2: -1, 2: 1})
data['gov_advice'] = pd.Categorical(data['gov_advice'], categories=[-1, 0, 1], ordered=True)
data['gov_advice'] = data['gov_advice'].map({1: 'Trust gov advice', 0: 'Neutral on gov advice', -1: 'Distrust gov advice'})
gov_advice = pd.get_dummies(data['gov_advice'], dtype=int)



var_in_X = [repeat, sex, age_grp]
df_X = pd.concat(var_in_X, axis=1)

var_in_Y = [hh_size, weekend, job, symp, mask, cor_ser_ill, prob_catch_cor, gov_advice] #vaccinated, ses, county_grp
df_Y = pd.concat(var_in_Y, axis=1)







print(f"Sample size {colored(len(data), 'yellow')}")
print(f"Running {colored(MODEL, 'yellow')} model")
print(f"{os.path.dirname(args['derived_dir'])}/{colored(os.path.basename(args['derived_dir']), 'yellow')}")
print(f"Repeats included: {colored(REPEATS, 'yellow')}")
print(data.groupby(['tail'])['nhh_nct'].describe())
print(f"tail = {colored(TAIL, 'yellow')}")
print(f"p0 = {colored(P0, 'yellow')}")

A = sum([df.shape[1] for df in var_in_X])
B = sum([df.shape[1] for df in var_in_Y])

mu  = data['tail'].mean() # sample mean

stan_data_0 = {
    "N": len(data),
    "A": A,
    "B": B,
    "Rep": repeat.shape[1],
    "Sex": sex.shape[1],
    "Age": age_grp.shape[1],
    "HH": hh_size.shape[1],
    "Weekend": weekend.shape[1],
    # "Geo": county_grp.shape[1],
    "Job": job.shape[1],
    "Symp": symp.shape[1],
    "Mask": mask.shape[1],
    # "Vacc": vaccinated.shape[1],
    # "Ses": ses.shape[1],
    "Cor": cor_ser_ill.shape[1],
    "Prob": prob_catch_cor.shape[1],
    "Gov": gov_advice.shape[1],
    
    "z": data['tail'].values,
    "X": df_X.values,
    "Y": df_Y.values,

    "nu": 2,
    "p0": P0,
    "nu1": 3,
    "nu2": 2,
    "nu3": 4,
    "s_square": 2,
    "tilde_sigma": np.sqrt(1/(mu*(1-mu))),
}



bern_model = stan_model(args['stan_dir'] / MODEL, args['main'])
bern_model.compile(force_compile=True)
bern_model.sample(stan_data_0, 
                 **{"chains": 4, "iter_warmup": 1000, "iter_sampling": 1000, 
                    "show_console": True, "seed": args['seed'], "refresh": 20,
                    })
bern_model.diagnose()
bern_model.save()



