import healpy as hp
import math
import numpy as np
import torch
import matplotlib.pyplot as plt
from common_imports import *
from tqdm import tqdm
import time
import sys, os
import pysm3
import pysm3.units as u
import warnings
import pickle
warnings.filterwarnings("ignore")

start_time = time.time()

# Add PartIII-project to the Python path
sys.path.append(os.path.abspath("../PartIII-Project"))
from cmb_tools_main import *

#sys.path.append('/scratch/gpfs/hshao/projectron/')
#import reprojection.reprojector as reprojector

from pixell import enmap, utils, enplot
from pixell import reproject
#from reprojection import reprojector
from pixell import enmap,utils,curvedsky,enplot

# Misc
seed = 4
np.random.seed(seed)
unit = r"$\mu K$"

# FGs
freq_obs = [93., 143., 220., 280.] # GHz
freq_names = [f'{freq}GHz' for freq in freq_obs]
fg_models = ["d1", "s1", "a2"]

# Map params
nside = 2048 # Set the resolution

# Define the multipole range you want to keep
lmin = 0
if nside*2 < 2000:
    lmax = nside*2
else:
    lmax=2000
N_freq = 2
N_constraints = 1 # 1 constraint on weights' sum for ILC/HILC

ell_hp = np.arange(lmax+1)
cl_scaling_hp = ell_hp * (ell_hp + 1) / (2 * np.pi)
