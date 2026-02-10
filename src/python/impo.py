import os
import re
import sys
import json
import numpy as np
import pandas as pd
import xarray as xr
import arviz as az
az.rcParams["plot.backend"] = "matplotlib"

from shutil import copy
import scipy.stats as stats
from pathlib import Path
from termcolor import colored
from scipy.signal import savgol_filter
from IPython.display import display

import plotly
import plotly.express as px
import plotly.graph_objs as go
import plotly.offline as pyo
from plotly.subplots import make_subplots
import plotly.io as pio
pio.kaleido.scope.mathjax = None

from IPython import get_ipython
if get_ipython().__class__.__name__ != 'NoneType':
    from itables import init_notebook_mode, show
    init_notebook_mode(all_interactive=False)
    get_ipython().run_line_magic('load_ext', 'autoreload')
    get_ipython().run_line_magic('autoreload', '1')
    get_ipython().run_line_magic('aimport', 'utils')
from utils import stan_model, merge_hdi, color_palette



