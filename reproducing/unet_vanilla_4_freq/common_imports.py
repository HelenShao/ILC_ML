import os, sys
from tqdm import tqdm
import time
import numpy as np
import matplotlib
import matplotlib.mlab as mlab
import matplotlib.pyplot as plt
import seaborn as sns
from plot_params import params
from matplotlib import cm
import matplotlib.pylab as pylab
import matplotlib.cbook
import logging
import torchvision
logging.getLogger('matplotlib').setLevel(logging.ERROR)
pylab.rcParams.update(params)
cols_default = plt.rcParams['axes.prop_cycle'].by_key()['color']
matplotlib.use('Agg')

def check_mkdir(directory: str="3_plots"):
    # Check if the subdir in current dir exists, if not, create it
    # if not os.path.exists(directory):
    #     os.makedirs(directory)
    os.makedirs(directory, exist_ok=True)

def save_plot(directory: str=None, plot_name: str=None, tight: bool=True):
    if tight == True:
        bbox_inches = 'tight'
    else:
        bbox_inches = None
    plt.savefig(f"./{directory}/{plot_name}.pdf", bbox_inches=bbox_inches)
    plt.close()
