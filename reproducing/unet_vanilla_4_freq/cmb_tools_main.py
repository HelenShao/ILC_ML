import numpy as np
import healpy as hp
import torch
import matplotlib
import os, sys
import matplotlib.cm as cm
import matplotlib.mlab as mlab
import matplotlib.pyplot as plt
import astropy.io.fits as fits
from astropy.constants import h, k_B
from astropy import units as u
import camb
from camb import model, initialpower
from common_imports import *
from tqdm import tqdm
import time
import pysm3
import pysm3.units as u

# Set seed for noise maps
torch.manual_seed(42)

def filter_patch(image, pix_size, ell_cutoff=200, filter_dir="high_ell"):
    """
    Remove small-scale structure by filtering out spherical harmonic modes ell > ell_cutoff.
    
    Parameters:
        image (2D array): Input 256x256 pixel patch
        ell_cutoff (int): ell cutoff
        
    Returns:
        filtered_image (2D array): Low-pass filtered image
    """
    N = image.shape[0]  # Assume square patch (256x256)
    ell_scale_factor = 2.0 * np.pi
    
    # 2D Fourier Transform of the image
    image_fft = np.fft.ifft2(np.fft.fftshift(image)) # np.fft.fft2(image)
    image_fft_shifted = np.fft.fftshift(image_fft)  # Shift zero frequency to the center

    # # Define the ell grid (convert Fourier frequencies to ell)
    # freqs = np.fft.fftfreq(N, d=pixel_size_arcmin / 60)  # Convert arcmin to degrees
    # kx, ky = np.meshgrid(freqs, freqs)  # Create grid of wavenumbers
    # ell_grid = np.sqrt(kx**2 + ky**2) * 360  # Convert to spherical harmonic ell

    # Create a 2D ell coordinate system using NumPy
    ones = np.ones(N)
    inds = (np.arange(N) + 0.5 - N / 2.0) / (N - 1.0)
    kX = np.outer(ones, inds) / (pix_size / 60.0 * np.pi / 180.0)
    kY = np.transpose(kX)

    K = np.sqrt(kX**2.0 + kY**2.0)
    ell_grid = K * ell_scale_factor

    # lower modes are masked out
    if filter_dir in ["high_ell", "small_scale"]:
        filter_mask = (ell_grid > ell_cutoff)

    # higher modes are masked out
    elif filter_dir in ["low_ell", "large_scale"]:
        filter_mask = (ell_grid < ell_cutoff)

    # Apply filter
    filtered_fft = image_fft_shifted * filter_mask

    # Inverse Fourier Transform
    filtered_fft = np.fft.ifftshift(filtered_fft)  # Shift back
    filtered_image = np.fft.ifft2(filtered_fft).real  # Convert back to real space

    return np.real(filtered_image)

def gen_pysm_fg_maps(components, obs_freq, nside):
    sky = pysm3.Sky(nside=nside, preset_strings=components)
    print("Foreground components: \n", sky.components)
    
    fg_pysm_maps = []
    for i, freq in enumerate(obs_freq):
        fg_pysm_map = sky.get_emission(obs_freq[i] * u.GHz)
        fg_pysm_map = fg_pysm_map.to(u.uK_CMB, equivalencies=u.cmb_equivalencies(obs_freq[i]*u.GHz))
        fg_pysm_maps.append(fg_pysm_map)

    return sky, fg_pysm_maps

def null_out_high_ells(alm, ell_threshold):
    alm_lmax = hp.Alm.getlmax(len(alm))
    ell, emm = hp.Alm.getlm(alm_lmax)
    alm[ell > ell_threshold] = 0
    
    return alm

def make_tensor(array):
    return torch.tensor(array, dtype=torch.float64)

def to_numpy(obj):
    # Check if the object is a PyTorch tensor
    if isinstance(obj, torch.Tensor):
        # Convert to NumPy array
        return obj.numpy()
    return obj

def check_if_tensor(obj):
    """
    Check if the given object is a PyTorch tensor.
    
    Parameters:
    - obj: The object to check.
    
    Raises:
    - TypeError: If the object is not a PyTorch tensor.
    """
    if not torch.is_tensor(obj):
        raise TypeError(f"Expected a PyTorch tensor, but got {type(obj).__name__}.")

def freq_scalings(freq_obs, mode='ClTT', lib_mode: str = 'Tensor'):
    """
    Returns frequency scaling for given *one* channel frequency
    """
    
    # Convert frequency from GHz to Hz
    freq_obs_hz = np.array(freq_obs) * 1e9

    # CMB reference temperature (in K)
    T_CMB0 = 2.725

    # Planck constant, Boltzmann constant, and speed of light (SI units)
    h_val   = h.value  # Planck constant in J.s
    k_B_val = k_B.value  # Boltzmann constant in J/K

    # Compute the frequency-dependent scaling factor (thermodynamic to brightness temperature)
    x = h_val * freq_obs_hz / (k_B_val * T_CMB0)
    freq_scaling_1 = (x**2 * np.exp(x)) / (np.exp(x) - 1)**2

    if mode == 'CMB_T':
        freq_scaling_1 = freq_scaling_1

    elif mode == 'ClTT':
        freq_scaling_1 = freq_scaling_1 ** 2
    
    if lib_mode == 'Tensor':
        freq_scaling_1 = make_tensor(freq_scaling_1)

    return freq_scaling_1

def cmb_frequency_scaling(input, freq_obs, mode: str = "CMB_T", lib_mode: str = 'Tensor'):
    """
    Applies CMB frequency scaling to power spectra (~T^2) or temperature map (~T).
    
    Parameters:
    ----------
    input : torch.Tensor or np.ndarray
        The original CMB map or ClTT power spectrum. If mode is 'Tensor', use torch.Tensor, 
        and for 'NumPy', use np.ndarray.
    
    freq_obs : float
        The observation frequency in GHz.
    
    mode : str, optional
        "CMB_T" for temperature scaling, or "ClTT" for power spectra scaling. Default is "CMB_T".
    
    lib_mode : str, optional
        Specifies the library mode to use: 'Tensor' for PyTorch or 'NumPy'. Default is 'Tensor'.
    
    Returns:
    -------
    scaled_input : torch.Tensor or np.ndarray
        The frequency-scaled input data, either a map or power spectrum.
    """

    # Convert frequency from GHz to Hz
    freq_obs_hz = freq_obs * 1e9

    # CMB reference temperature (in K)
    T_CMB0 = 2.725

    # Planck constant, Boltzmann constant, and speed of light (SI units)
    h_val = h.value  # Planck constant in J.s
    k_B_val = k_B.value  # Boltzmann constant in J/K

    if lib_mode == 'Tensor':
        check_if_tensor(input)  # Ensure input is a tensor

        # Compute the frequency-dependent scaling factor (thermodynamic to brightness temperature)
        x = torch.tensor(h_val * freq_obs_hz / (k_B_val * T_CMB0), dtype=torch.float64).clone().detach()
        freq_scaling = (x**2 * torch.exp(x)) / (torch.exp(x) - 1)**2

        # Apply scaling based on the mode
        if mode == "ClTT":
            return freq_scaling**2, input * freq_scaling**2  # For power spectrum (~T^2)
        elif mode == "CMB_T":
            return freq_scaling, input * freq_scaling  # For temperature map (~T)
        else:
            raise ValueError(f"Unrecognized mode: {mode}. Choose either 'ClTT' or 'CMB_T'.")

    elif lib_mode == 'NumPy':
        # Ensure input is a NumPy array
        if isinstance(input, torch.Tensor):
            raise TypeError("Expected NumPy array for 'NumPy' mode, but got torch.Tensor.")
        
        # Compute the frequency-dependent scaling factor
        x = h_val * freq_obs_hz / (k_B_val * T_CMB0)
        freq_scaling = (x**2 * np.exp(x)) / (np.exp(x) - 1)**2

        # Apply scaling based on the mode
        if mode == "ClTT":
            return input * freq_scaling**2  # For power spectrum (~T^2)
        elif mode == "CMB_T":
            return input * freq_scaling  # For temperature map (~T)
        else:
            raise ValueError(f"Unrecognized mode: {mode}. Choose either 'ClTT' or 'CMB_T'.")

    else:
        raise ValueError(f"Unrecognized lib_mode: {lib_mode}. Choose either 'Tensor' or 'NumPy'.")
  ###############################

def coord_space(N, pix_size, mode: str = 'Tensor'):
    """
    Creates a 2D array representing the multipole moments in 
    Fourier space based on real-space pixel coordinates.

    Parameters:
    ----------
    N : int
        The number of pixels along one dimension of the map (N x N).
    
    pix_size : float
        The size of each pixel in arcminutes.
    
    mode : str, optional
        Specifies the return type: 'Tensor' (PyTorch) or 'NumPy'. Default is 'Tensor'.
    
    Returns:
    -------
    ell2d : torch.Tensor or np.ndarray
        A 2D array containing multipole moments in Fourier space.
    """
    if mode == 'Tensor':
        inds = torch.linspace(-0.5, 0.5, N)  # Array of size N between -0.5 and +0.5
        X, Y = torch.meshgrid(inds, inds)    # Construct grid of X and Y coordinates
        R = torch.sqrt(X**2. + Y**2.)        # Radial component R

        pix_to_rad = (pix_size / 60. * torch.pi / 180.)  # Convert from arcminutes to radians
        ell_scale_factor = 2. * torch.pi / pix_to_rad    # Relating angular size to multipoles
        ell2d = R * ell_scale_factor                     # Fourier space equivalent of R vector

    elif mode == 'NumPy':
        inds = np.linspace(-0.5, 0.5, N)  # NumPy version of the same logic
        X, Y = np.meshgrid(inds, inds)
        R = np.sqrt(X**2. + Y**2.)

        pix_to_rad = (pix_size / 60. * np.pi / 180.)
        ell_scale_factor = 2. * np.pi / pix_to_rad
        ell2d = R * ell_scale_factor

        ####

        # make a 2D real space coordinate system
        inds = np.linspace(-0.5, 0.5, N)
        X, Y = np.meshgrid(inds, inds)
        # radial component R
        R = np.sqrt(X**2.0 + Y**2.0)

        # now make a 2D CMB power spectrum
        pix_to_rad = (
            pix_size / 60.0 * np.pi / 180.0
        )  # going from pix_size in arcmins to degrees and then degrees to radians
        ell_scale_factor = (
            2.0 * np.pi / pix_to_rad
        )  # now relating the angular size in radians to multipoles
        ell2d = (
            R * ell_scale_factor
        )  # making a fourier space analogue to the real space R vector

    else:
        raise ValueError(f"Unsupported mode: {mode}. Choose either 'Tensor' or 'NumPy'.")
    
    return ell2d
    ###############################

def FT_random_map(N, seed=42, mode: str = 'Tensor'):
    """
    Generates a realization of a standard Gaussian random field 
    and transforms it into Fourier space.
    
    Parameters:
    ----------
    N : int
        The number of pixels along one dimension of the map (N x N).
    
    seed : int, optional
        Seed for reproducibility of the random map.
    
    mode : str, optional
        Specifies the return type: 'Tensor' (PyTorch) or 'NumPy'. Default is 'Tensor'.
    
    Returns:
    -------
    FT_random_array : torch.Tensor or np.ndarray
        A Fourier space realization of the random Gaussian map.
    """
    if mode == 'Tensor':
        torch.manual_seed(seed)
        random_array = torch.normal(0, 1, (N, N))  # Standard Gaussian random field

        # Go into Fourier space (PyTorch)
        FT_random_array = torch.fft.fft2(random_array)

    elif mode == 'NumPy':
        np.random.seed(seed)
        random_array = np.random.normal(0, 1, (N, N))  # Standard Gaussian random field

        # Go into Fourier space (NumPy)
        FT_random_array = np.fft.fft2(random_array)

        ###
        # now make a realization of the CMB with the given power spectrum in real space
        random_array = np.random.normal(0, 1, (N, N))
        FT_random_array = np.fft.fft2(
            random_array
        )  # take FFT since we are in Fourier space

    else:
        raise ValueError(f"Unsupported mode: {mode}. Choose either 'Tensor' or 'NumPy'.")

    return FT_random_array
  ###############################

def ell2d_to_pixel(FT_2d, pix_size, mode: str = 'Tensor'):
    """
    Converts a Fourier space map into real space (pixel space) 
    and returns the real part of the map.
    
    Parameters:
    ----------
    FT_2d : torch.Tensor or np.ndarray
        A 2D Fourier space map.
    
    pix_size : float
        The size of each pixel in arcminutes.
    
    mode : str, optional
        Specifies whether to use 'Tensor' (PyTorch) or 'NumPy'. Default is 'Tensor'.
    
    Returns:
    -------
    real_map : torch.Tensor or np.ndarray
        The real-space map (only the real component).
    """
    pix_to_rad = (pix_size / 60. * np.pi / 180.) if mode == 'NumPy' else (pix_size / 60. * torch.pi / 180.)

    if mode == 'Tensor':
        # Fourier -> configuration space (inverse FFT with PyTorch)
        map = torch.fft.ifft2(torch.fft.fftshift(FT_2d))
        map /= pix_to_rad

        # Only return the real component
        real_map = torch.real(map)

    elif mode == 'NumPy':
        # Fourier -> configuration space (inverse FFT with NumPy)
        map = np.fft.ifft2(np.fft.fftshift(FT_2d))
        map /= pix_to_rad

        # Only return the real component
        real_map = np.real(map)

    else:
        raise ValueError(f"Unsupported mode: {mode}. Choose either 'Tensor' or 'NumPy'.")

    return real_map
  ###############################

# Basic F.G Model
def fg_model(lmax, mode: str = 'Tensor'):
    """
    Generates the foreground power spectrum Cl as a function of multipole moment `l`.

    Parameters:
    ----------
    lmax : int
        The maximum multipole moment.
    
    mode : str, optional
        Determines the type of array returned, either as a `Tensor` (default) or `NumPy` array.

    Returns:
    -------
    ell : torch.Tensor or np.ndarray
        The array of multipole moments up to `lmax`.
    
    Cl : torch.Tensor or np.ndarray
        The foreground power spectrum Cl = 1 / ell. Handles ell = 0 case to avoid division by zero.
    """
    if mode == 'Tensor':
        ell = torch.tensor(np.arange(1, lmax), dtype=torch.float64)  # start from 1 to avoid division by zero
        Cl = 20000 / ell
        Cl = torch.cat((torch.zeros(1), Cl))  # Add Cl = 0 for ell = 0
        ell = torch.tensor(np.arange(lmax), dtype=torch.float64)
    else:
        ell = np.arange(1, lmax)
        Cl = 20000 / ell
        Cl = np.concatenate(([0], Cl))  # Add Cl = 0 for ell = 0
        ell = np.arange(lmax)
    return ell, Cl

def dust_scaling(freq,dust_exponent,reference_frequency):
        dust_scaling = (freq / reference_frequency)** dust_exponent
        return(dust_scaling)

def synch_scaling(freq,synch_exponent,reference_frequency):
    synch_scaling = (freq / reference_frequency)** synch_exponent
    return(synch_scaling)

def rj2cmb(freq_obs):
    T_CMB = 2.72548
    h_val = h.value
    k = k_B.value
    H_OVER_KT_CMB = h_val * 1e9 / k / T_CMB
    x = torch.tensor(H_OVER_KT_CMB * freq_obs)
    return ((torch.exp(x) - 1) / x)**2 / torch.exp(x)

def make_map(N, pix_size, ell, theory_spectrum, mode: str = 'Tensor', 
                        cl_scale:bool=True, fg_rescaling: bool= False, freq_scale: bool=True, 
                        freq_scale_mode: str='ClTT', freq_obs: float=100.0, fg_exponent:float= 1.7, 
                        fg_reference_freq:float=90., fg_model: str='dust', 
                        ):
    """
    Generates a CMB map realization from a given power spectrum ClTT.

    Parameters:
    ----------
    N : int
        The number of pixels in the linear dimension of the map.
    
    pix_size : float
        The size of each pixel in arcminutes, which controls the resolution of the map.
    
    ell : torch.Tensor or np.ndarray
        The multipole moments associated with the power spectrum.
    
    theory_spectrum : torch.Tensor or np.ndarray
        The input power spectrum 

    cl_scale : bool, default=True
        If True, scales Dltt to Cltt by multiplying by 2pi/(l*(l+1))

    freq_scale: bool, default=True
    
    freq_scale_mode: str, form of scaling the frequency of measured CMB temp: 
                     map level ('CMB_T') or power spectrum level ('ClTT')
    
    freq_obs : float, optional
        The observation frequency in GHz (e.g., 150 GHz, 217 GHz).
    
    mode : str, optional
        Specifies the mode of operation: 'Tensor' (PyTorch) or 'NumPy'. Default is 'Tensor'.
    
    Returns:
    -------
    CMB_T : torch.Tensor or np.ndarray
        The generated CMB temperature map in real space.
    """

    # Scale ClTT to the observation frequency using the blackbody spectrum
    theory_spectrum_copy = theory_spectrum
    theory_spectrum_copy[0] = 0.0  # Set the monopole and dipole to zero
    theory_spectrum_copy[1] = 0.0

    if freq_scale == True:
        freq_scale_factor, theory_spectrum = cmb_frequency_scaling(theory_spectrum, freq_obs, mode=freq_scale_mode, lib_mode=mode)

    if mode == 'Tensor':
        check_if_tensor(theory_spectrum)

        if cl_scale == True:
            theory_spectrum = theory_spectrum * 2 * torch.pi / (ell * (ell + 1.))
            theory_spectrum_copy = theory_spectrum_copy * 2 * torch.pi / (ell * (ell + 1.))

        theory_spectrum[0] = 0.0  # Set the monopole and dipole to zero
        theory_spectrum[1] = 0.0

        # Create a 2D coordinate system in Fourier space
        ell2d = coord_space(N, pix_size, mode=mode)

        # Initialize a 2D CMB power spectrum container
        theory_spectrum_expanded = torch.zeros(int(ell2d.max()) + 1)
        theory_spectrum_expanded_copy = torch.zeros(int(ell2d.max()) + 1)

        theory_spectrum_expanded[0:theory_spectrum.size(0)] = theory_spectrum
        theory_spectrum_expanded_copy[0:theory_spectrum_copy.size(0)] = theory_spectrum_copy

        # Create the 2D Cl spectrum based on the pixel scale
        theory_spectrum2d = theory_spectrum_expanded[ell2d.int()]
        theory_spectrum_2d_copy = theory_spectrum_expanded_copy[ell2d.int()]

        # Generate a realization of the CMB with the given power spectrum
        # FT_random_array_for_T = FT_random_map(N, mode=mode)
        
        # now make a realization of the CMB with the given power spectrum in real space
        FT_random_array_for_T = torch.normal(0, 1, (N, N))
        FT_random_array_for_T = torch.fft.fft2(
            FT_random_array_for_T
        )  # take FFT since we are in Fourier space
        
        FT_2d = torch.sqrt(theory_spectrum2d) * FT_random_array_for_T  # Power spectrum ~ T^2
        FT_2d_og = torch.sqrt(theory_spectrum_2d_copy) * FT_random_array_for_T

        # Move from Fourier space to real space
        map_real = ell2d_to_pixel(FT_2d, pix_size, mode=mode)
        map_real_og = ell2d_to_pixel(FT_2d_og, pix_size, mode=mode)

        # FG Rescaling
        if fg_rescaling == True:

            # make a 2D real space coordinate system
            onesvec = torch.ones(N)
            inds  = (torch.arange(N)+.5 - N/2.) /(N-1.) # create an array of size N between -0.5 and +0.5
            # compute the outer product matrix: X[i, j] = onesvec[i] * inds[j] for i,j 
            # in range(N), which is just N rows copies of inds - for the x dimension
            X = torch.outer(onesvec,inds) 
            # compute the transpose for the y dimension
            Y = torch.transpose(X, 0, 1)

            ## CMB map with foregrounds
            #Fg = make_map(N,pix_size,ell,Dl_fg, mode=mode, cl_scale=False, freq_scale=False)

            map_real = np.abs(map_real)+((0.5-Y)*50)   #dust - with arbitrary gradient term added

            if fg_model == 'dust':
                fg_map_scaling = dust_scaling(freq_obs,fg_exponent,fg_reference_freq)*rj2cmb(freq_obs)
                map_real = map_real * fg_map_scaling
            
            elif fg_model == 'synch':
                fg_map_scaling = synch_scaling(freq_obs,fg_exponent,fg_reference_freq)*rj2cmb(freq_obs)
                map_real = map_real * fg_map_scaling

            else: raise Exception("Foreground model not recognized. choose 'dust' or 'synch'.")

        # Plot more realistic fg
        # if plot==True:
        #     Plot_CMB_Map(CMB_T,c_min,c_max,X_width,Y_width)
        #     save_plot(directory, 'CMB_T')
        #     cmb_modules.Plot_CMB_Map(Fg2,0,100,X_width,Y_width)
        #     save_plot(directory, f'Fg_{freq}_rescaled.pdf')

    elif mode == 'NumPy':
        if cl_scale == True:
            theory_spectrum = theory_spectrum * 2 * np.pi / (ell * (ell + 1.))
        
        theory_spectrum[0] = 0.0
        theory_spectrum[1] = 0.0

        # # Create a 2D coordinate system in Fourier space
        ell2d = coord_space(N, pix_size, mode=mode)

        # Initialize a 2D CMB power spectrum container
        theory_spectrum_expanded = np.zeros(int(ell2d.max()) + 1)
        theory_spectrum_expanded[0:theory_spectrum.size] = theory_spectrum

        # Create the 2D Cl spectrum based on the pixel scale
        theory_spectrum2d = theory_spectrum_expanded[ell2d.astype(int)]

        # Generate a realization of the CMB with the given power spectrum
        #FT_random_array_for_T = FT_random_map(N, mode=mode)
        
        # now make a realization of the CMB with the given power spectrum in real space
        FT_random_array_for_T = np.random.normal(0, 1, (N, N))
        FT_random_array_for_T = np.fft.fft2(
            FT_random_array_for_T
        )  # take FFT since we are in Fourier space
        FT_2d = np.sqrt(theory_spectrum2d) * FT_random_array_for_T  # Power spectrum ~ T^2

        # Move from Fourier space to real space
        map_real = ell2d_to_pixel(FT_2d, pix_size, mode=mode)

        ## make a plot of the 2D cmb simulated map in Fourier space, note the x and y axis labels need to be fixed
        # Plot_CMB_Map(np.real(np.conj(FT_2d)*FT_2d*ell2d * (ell2d+1)/2/np.pi),0,np.max(np.conj(FT_2d)*FT_2d*ell2d * (ell2d+1)/2/np.pi),ell2d.max(),ell2d.max())  ###

        # # move back from ell space to real space
        # CMB_T = np.fft.ifft2(np.fft.fftshift(FT_2d))
        # # move back to pixel space for the map
        # pix_to_rad = (pix_size / 60. * np.pi / 180.)
        # CMB_T = CMB_T / pix_to_rad
        # # we only want to plot the real component
        # CMB_T = np.real(CMB_T)

    else:
        raise ValueError(f"Unsupported mode: {mode}. Choose either 'Tensor' or 'NumPy'.")

    if freq_scale == True:
        return freq_scale_factor, map_real, map_real_og

    elif fg_rescaling == True:
        return fg_map_scaling, map_real, map_real_og
        
    else:
        print("Not scaling frequency, returning only map!")
        return map_real
  ###############################

def Plot_CMB_Map(Map_to_Plot, c_min, c_max, X_width, Y_width):
    """
    Plots a 2D CMB map with color scaling and labels.

    Parameters:
    ----------
    Map_to_Plot : torch.Tensor or np.ndarray
        The 2D map to be plotted. If it is a torch.Tensor, it will be converted to NumPy array.
    
    c_min : float
        Minimum value for color scaling.
    
    c_max : float
        Maximum value for color scaling.
    
    X_width : float
        The width of the map in degrees (x-axis).
    
    Y_width : float
        The height of the map in degrees (y-axis).
    
    Returns:
    -------
    None
    """
    # Convert the map to NumPy if it is a torch.Tensor
    if isinstance(Map_to_Plot, torch.Tensor):
        Map_to_Plot = Map_to_Plot.cpu().numpy()

    # Plot the map
    print("Map mean:", np.mean(Map_to_Plot), "Map RMS:", np.std(Map_to_Plot))
    plt.gcf().set_size_inches(10, 10)
    im = plt.imshow(Map_to_Plot, interpolation='bilinear', origin='lower', cmap=cm.RdBu_r)
    im.set_clim(c_min, c_max)
    im.set_extent([0, X_width, 0, Y_width])
    plt.ylabel(r"Angle $[^\circ]$")
    plt.xlabel(r"Angle $[^\circ]$")

    # Add colorbar
    ax = plt.gca()
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = plt.colorbar(im, cax=cax, label="Temperature [uK]")
  ###############################

def make_CMB_FG_map(N, pix_size, lmax, fg_model, mode: str = 'Tensor'):
    """
    Generates a realization of a simulated CMB foreground map given foreground power spectrum model.
    `fg_model`. The map is generated using a Gaussian random field in Fourier space, 
    and then transformed into real space to produce a spatial map.

    Parameters:
    ----------
    N : int
        The number of pixels along one dimension of the square map. Total map will be N x N.

    pix_size : float
        The size of each pixel in radians. This defines the resolution of the generated map.

    lmax : int
        Maximum multipole moment (angular frequency) for which the power spectrum is evaluated.

    fg_model : function
        A Python function that returns the foreground power spectrum `Cl` as a function of 
        the multipole moment `l`.

    mode : str, optional
        Determines whether to use 'Tensor' (PyTorch) or 'NumPy'. Default is 'Tensor'.

    Returns:
    -------
    FG_map : torch.Tensor or np.ndarray
        A 2D tensor (N x N) in real space if mode is 'Tensor', or a NumPy array if mode is 'NumPy'.
    
    Notes:
    -----
    - The random seed is currently commented out (`np.random.seed(100)`). Uncommenting this 
      would make the map generation reproducible.
    - This map is purely for foreground analysis and does not include any CMB signal itself, 
      only the foreground based on the input model.
    - The foreground power spectrum `fg_model` should be a well-behaved function that returns 
      positive values for all `l` between 0 and `lmax`.
    
    Example Usage:
    -------------
    To generate a foreground map with 512 x 512 pixels, pixel size of 0.001 radians, and 
    a maximum multipole moment of 2000 using a custom foreground model:
    
    >>> N = 512
    >>> pix_size = 0.001
    >>> lmax = 2000
    >>> fg_model = lambda l: fg_cl(l)  # Assuming fg_cl is your predefined foreground power spectrum
    >>> fg_map = make_CMB_FG_map(N, pix_size, lmax, fg_model)
    """
    
    # Get the Cl_FG (foreground power spectrum)
    ell, Cl_FG = fg_model(lmax, mode=mode)

    if mode == 'Tensor':
        # Create 2D real space coordinate system using torch
        ell2d = coord_space(N, pix_size, mode='Tensor')  # Generate 2D ell grid (torch.Tensor)

        # Create a container to hold the 2D power spectrum, expanded to match 2D ell
        ClFG_expanded = torch.zeros(int(ell2d.max()) + 1)
        ClFG_expanded[:Cl_FG.size(0)] = Cl_FG  # Fill in power spectrum values up to lmax

        # Map the 1D Cl_FG onto the 2D grid
        ClFG2d = ClFG_expanded[ell2d.int()]

        # Generate a random map in Fourier space (Gaussian random field)
        FT_random_array_FG = FT_random_map(N, mode='Tensor')
        FT_2d = torch.sqrt(ClFG2d) * FT_random_array_FG

        # Transform back to pixel space from Fourier space
        FG_map = ell2d_to_pixel(FT_2d, pix_size, mode='Tensor')

    elif mode == 'NumPy':
        # Create 2D real space coordinate system using NumPy
        ell2d = coord_space(N, pix_size, mode='NumPy')  # Generate 2D ell grid (np.ndarray)

        # Create a container to hold the 2D power spectrum, expanded to match 2D ell
        ClFG_expanded = np.zeros(int(ell2d.max()) + 1)
        ClFG_expanded[:Cl_FG.size] = Cl_FG  # Fill in power spectrum values up to lmax

        # Map the 1D Cl_FG onto the 2D grid
        ClFG2d = ClFG_expanded[ell2d.astype(int)]

        # Generate a random map in Fourier space (Gaussian random field)
        FT_random_array_FG = FT_random_map(N, mode='NumPy')
        FT_2d = np.sqrt(ClFG2d) * FT_random_array_FG

        # Transform back to pixel space from Fourier space
        FG_map = ell2d_to_pixel(FT_2d, pix_size, mode='NumPy')

    else:
        raise ValueError(f"Unsupported mode: {mode}. Choose either 'Tensor' or 'NumPy'.")

    return FG_map

def fg_cl(freq_obs, lmax, synch_exponent, dust_exponent, reference_frequency, mode, plot:bool=True, directory=None):
    """ 
    Creates a "dust" f.g map and "synch" f.g map for given freq channel. 
    note that each channel will usually have both 
    """
    
    # FG model and ell scaling
    ell, cl_fg = fg_model(lmax, mode = mode)
    fg_scale = ell * (ell+1.)/2. / np.pi # will invert when plotting fg cl but dont want to add scaled fg to (unscaled) cltt
    cl_fg = cl_fg/fg_scale
    cl_fg[0] = 0.0

    # Synchrotron Cl
    synch_scale_factor = synch_scaling(freq_obs, synch_exponent, reference_frequency)*rj2cmb(freq_obs)
    synch_cl = cl_fg * synch_scale_factor ** 2 # squared for Cl level (?)

    # Dust Cl
    dust_scale_factor = dust_scaling(freq_obs, dust_exponent, reference_frequency)*rj2cmb(freq_obs)
    dust_cl = cl_fg * dust_scale_factor ** 2

    if plot==True:
        fig, ax = plt.subplots()

        plt.title(f"Foreground Spectra: {freq_obs} GHz")
        plot_semilogy(ell, synch_cl, 1, r"synch $C_{\ell}$", ax=ax)
        plot_semilogy(ell, dust_cl, 1, r"dust $C_{\ell}$",ax=ax)
        ax.set_xlabel(r'$\ell$')
        ax.set_title('Foregrounds Spectra')
        save_plot(directory, f'fg_cl_plot_{freq_obs}_GHZ')
        plt.close()
        
    return synch_cl, dust_cl

def fg_cl_multifreq(freq_obs, lmax, synch_exponent, dust_exponent, reference_frequency, mode, plot:bool=True, directory=None):
    """ Returns tuple of synch cl and dust cl """
    # FG model and ell scaling
    ell, cl_fg = fg_model(lmax, mode = mode)
    fg_scale = ell * (ell+1.)/2. / np.pi # will invert when plotting fg cl but dont want to add scaled fg to (unscaled) cltt
    cl_fg = cl_fg/fg_scale
    cl_fg[0] = 0.0

    # Synchrotron Cl
    ind = 0
    synch_scale_factor = synch_scaling(freq_obs[ind], synch_exponent, reference_frequency)*rj2cmb(freq_obs[ind])
    synch_cl = cl_fg * synch_scale_factor **2 # squared for Cl level (?)

    # Dust Cl
    ind = 1
    dust_scale_factor = dust_scaling(freq_obs[ind], dust_exponent, reference_frequency)*rj2cmb(freq_obs[ind])
    dust_cl = cl_fg * dust_scale_factor ** 2

    if plot==True:
        plot_spectra(ell, synch_cl, label="synch cl")
        plot_spectra(ell, dust_cl, label="dust cl")
        save_plot(directory, 'fg_cl_plot')
        
    return synch_cl, dust_cl

  
########################################## Power Spectra Tools ##############################################################
def calculate_2d_spectrum(Map1, Map2, delta_ell, ell_max, pix_size, N, lib_mode: str = 'Tensor'):
    """
    Calculates the power spectrum of a 2D map by FFTing, squaring, and azimuthally averaging.

    Parameters:
    ----------
    Map1, Map2 : torch.Tensor or np.ndarray
        Input 2D maps for which the cross-power spectrum is calculated.
    
    delta_ell : float
        The width of the ell bins.
    
    ell_max : float
        The maximum multipole moment (ell) to consider for the power spectrum.
    
    pix_size : float
        The pixel size in arcminutes.
    
    N : int
        The number of pixels in one dimension of the map (assumed square map of size NxN).
    
    lib_mode : str, optional
        Specifies the library mode to use: 'Tensor' for PyTorch or 'NumPy'. Default is 'Tensor'.
    
    Returns:
    -------
    ell_array : torch.Tensor or np.ndarray
        Array of ell values (multipole moments) for the power spectrum bins.
    
    CL_array : torch.Tensor or np.ndarray
        Cross-power spectrum values for the ell bins.
    """
    
    N = int(N)  # Ensure N is an integer
    ell_scale_factor = 2.0 * np.pi

    if lib_mode == 'Tensor':
        # Ensure inputs are tensors
        check_if_tensor(Map1)
        check_if_tensor(Map2)

        """Calculates the power spectrum of a 2D map by FFTing, squaring, and azimuthally averaging."""
        N = int(N)

        # Ensure input maps are NumPy arrays for FFT
        if hasattr(Map1, 'numpy'):
            Map1 = Map1.numpy()
        if hasattr(Map2, 'numpy'):
            Map2 = Map2.numpy()

    elif lib_mode == 'NumPy':
        # Ensure inputs are numpy arrays
        if isinstance(Map1, torch.Tensor) or isinstance(Map2, torch.Tensor):
            raise TypeError("Expected NumPy arrays for 'NumPy' mode, but got torch.Tensors.")

    # Create a 2D ell coordinate system using NumPy
    ones = np.ones(N)
    inds = (np.arange(N) + 0.5 - N / 2.0) / (N - 1.0)
    kX = np.outer(ones, inds) / (pix_size / 60.0 * np.pi / 180.0)
    kY = np.transpose(kX)

    K = np.sqrt(kX**2.0 + kY**2.0)
    ell2d = K * ell_scale_factor

    # Number of bins for the power spectrum
    N_bins = int(ell_max / delta_ell)
    ell_array = np.arange(N_bins)
    CL_array = np.zeros(N_bins)

    # 2D Fourier transform of the input maps
    FMap1 = np.fft.ifft2(np.fft.fftshift(Map1))
    FMap2 = np.fft.ifft2(np.fft.fftshift(Map2))
    PSMap = np.fft.fftshift(np.real(np.conj(FMap1) * FMap2))

    # Fill out the power spectrum bins
    for i in range(N_bins):
        ell_array[i] = (i + 0.5) * delta_ell
        inds_in_bin = np.where((ell2d >= (i * delta_ell)) & (ell2d < ((i + 1) * delta_ell)))
        CL_array[i] = np.mean(PSMap[inds_in_bin])

    if lib_mode == 'Tensor':
        # Convert the results to a tensor and apply scaling
        CL_tensor = torch.tensor(CL_array).clone().detach() * torch.sqrt(torch.tensor(pix_size) / 60.0 * np.pi / 180.0) * 2.0
        
        return (torch.tensor(ell_array).clone().detach(), CL_tensor)

    elif lib_mode == 'NumPy':
        # Rescale the power spectrum by pixel size
        scaling_factor = np.sqrt(pix_size / 60.0 * np.pi / 180.0) * 2.0
        return ell_array, CL_array * scaling_factor

    else:
        raise ValueError(f"Unrecognized lib_mode: {lib_mode}. Choose either 'Tensor' or 'NumPy'.")
  ##############################################################

def plot_semilogy(ell, spectra, prefactor, title, lib_mode: str = 'Tensor', ls='-', lw=1, ax=None):
    """
    Returns semi-logarithmic plot of given spectra.

    Parameters:
    ----------
    ell : torch.Tensor or np.ndarray
        The x-axis values (could be a NumPy array or PyTorch tensor).
    
    spectra : torch.Tensor or np.ndarray
        The y-axis values (could be a NumPy array or PyTorch tensor).
    
    prefactor : torch.Tensor or np.ndarray
        A scaling factor to apply to the spectra.
    
    title : str
        The title for the plot.
    
    lib_mode : str, optional
        Specifies the library mode to use: 'Tensor' for PyTorch or 'NumPy'. Default is 'Tensor'.
    """
    if ax is None:
        fig, ax = plt.subplots()
    
    if lib_mode == 'Tensor':
        # Ensure all inputs are tensors and convert to NumPy arrays for plotting
        ell = ell.numpy() if hasattr(ell, 'numpy') else ell
        spectra = spectra.numpy() if hasattr(spectra, 'numpy') else spectra
        prefactor = prefactor.numpy() if hasattr(prefactor, 'numpy') else prefactor
    
    elif lib_mode == 'NumPy':
        # Ensure all inputs are NumPy arrays
        if isinstance(ell, torch.Tensor):
            ell = ell.numpy()
        if isinstance(spectra, torch.Tensor):
            spectra = spectra.numpy()
        if isinstance(prefactor, torch.Tensor):
            prefactor = prefactor.numpy()

    else:
        raise ValueError(f"Unrecognized lib_mode: {lib_mode}. Choose either 'Tensor' or 'NumPy'.")

    # Plotting
    ax.semilogy(ell, spectra * prefactor, label=title, ls=ls, lw=lw)
    ax.set_xlabel(r'$\ell$')
    ax.set_ylabel(r'$C_\ell$')
    # ax.set_xlim([3, lmax]) # need to define lmax
    ax.legend()
    ax.set_title(title)
    plt.grid(False)
    #plt.show()

def beam(fwhm, ell, mode: str='Cl', input_map=None):
    check_if_tensor(ell)

    if mode == 'Cl':
        sigma = fwhm / (torch.sqrt(torch.log(2) / 8))
        sigma = torch.tensor(sigma, dtype=torch.float64)
        return torch.exp(-0.5 * ell * (ell+1) * sigma**2)

    elif mode == 'map':
        print("Applied smoothing to input! Ouput is smoothed map")
        #fwhm = np.sqrt(8*np.log(2))*sigma
        return hp.smoothing(input_map, fwhm=fwhm)

    else: raise Exception("Invalid mode. Choose either 'Cl' or 'map'.")


def plot_spectra(ell, cl, label):
    fig, ax = plt.subplots()
    
    if torch.is_tensor(ell):
        ell = ell.numpy()
    if torch.is_tensor(cl):
        cl = cl.numpy()
    ax.semilogy(ell, cl, label=label)
    ax.legend()

def simulate_cmb_fullsky(theory_file, lmax, nside, plot:bool=True, mode='Tensor', 
                            directory=None, save=True, title = f"Simulated CMB Temperature Map", unit = r"$\mu$K",
                            output_fits_file:str=None):

    """ For a given theory Cl and lmax,
    returns ell, clTT, healpy (full-sky) realization of CMB TT map, & spherical harmonics (alm)"""
    
    ell, DlTT = np.loadtxt(theory_file, usecols=(0, 1), unpack=True)[:, :lmax]
    cl_scaling = ell * (ell + 1) / (2 * np.pi)
    cl_tt = DlTT / cl_scaling 
    cl_tt[:2] = 0.0
    print("max cltt true: ", np.max(cl_tt))
    # print(np.shape(cl_tt))

    #alm = np.real(hp.synalm(cl_tt, lmax=lmax, new=True))
    #cmb_true_map = hp.alm2map(alm, nside=nside, lmax=lmax)
    # Generate true map and compute alms from map
    cmb_true_map = hp.synfast(cl_tt, nside)
    alm = hp.map2alm(cmb_true_map, lmax=lmax)

    if output_fits_file is not None:
        # output_fits_file = "cmb_temperature_map.fits"
        hp.write_map(output_fits_file, cmb_true_map, overwrite=True)
        print(f"Saved CMB temperature map to {output_fits_file}")

    if plot == True:
        # Plot spectrum to check
        plt.title("True CMB TT Spectrum")
        plot_spectra(ell, cl_tt*cl_scaling, r'$C_{\ell}^{TT}$')
        plt.ylabel(rf"$\ell (\ell+1) / 2\pi \, C_{{\ell}}^{{TT}} $")
        save_plot(directory, 'True_CMB_ClTT')
        plt.close()

        # Plot CMB map
        hp.mollview(cmb_true_map, title=title, unit=unit, min=-500, max=500)
        save_plot(directory, f'CMB_T_map_true')
        plt.close()

        hp.projview(
            cmb_true_map,
            title=f"Simulated CMB Temperature Map",
            cmap="wmap",
            #rlabel=r"A$_{\mathrm{ex. 4}}$",
            #llabel=r"$I$",
            unit=unit,
            fontname="serif",
            min=-100,
            max=100,
            sub=122,
        );
        plt.tight_layout();

        print(f"Saved plots to directory: {directory}!")

    if save == True:
        np.save(f'{directory}/cl_fid.npy', cl_tt)
        np.save(f'{directory}/cmb_map_fid.npy', cmb_true_map)
        np.save(f'{directory}/ell_fid.npy', ell)
        np.save(f'{directory}/alm_fid.npy', alm)
        print(f'Saved outputs to directory: {directory}!')

    if mode == 'Tensor':
        ell = make_tensor(ell)
        cl_tt = make_tensor(cl_tt)
        cmb_true_map = make_tensor(cmb_true_map)
        alm = make_tensor(alm)
        print('Converted everything to tensor!')

    return ell, cl_tt, cmb_true_map, alm

def beam(fwhm, ell, mode: str='Cl', input_map=None):
    check_if_tensor(ell)

    if mode == 'Cl':
        sigma = fwhm**2 / np.log(2) / 8
        return torch.exp(-0.5 * ell * (ell+1) * sigma**2)

    elif mode == 'map':
        print("Applied smoothing to input! Ouput is smoothed map")
        #fwhm = np.sqrt(8*np.log(2))*sigma
        return hp.smoothing(input_map, fwhm=fwhm)

    else: raise Exception("Invalid mode. Choose either 'Cl' or 'map'.")

##############################################################
##############################################################

def main():
    directory = "./main_cmb_tools_main"
    freq_obs = torch.tensor(150.0)  # GHz
    lmax = torch.tensor(5000)        # Multipole limit
    N = torch.tensor(2**10)          # Number of pixels in linear dimension
    pix_size = torch.tensor(0.5)     # Pixel size in arcminutes
    X_width = (N * pix_size / 60.0).float()  # Horizontal map width in degrees
    Y_width = (N * pix_size / 60.0).float()  # Vertical map width in degrees
    delta_ell = torch.tensor(50.0)   # Step size in ell
    c_min = torch.tensor(-400.0)     # Minimum for color bar
    c_max = torch.tensor(400.0)      # Maximum for color bar
    ell_max = torch.tensor(5000.0)   # Maximum ell value

    ######################### Test functions ########################

    # 1. Load the power spectra from the CAMB output file
    theory_file = "CAMB_fiducial_cosmo_scalCls.dat"  # Your existing CAMB output file
    ell, DlTT = np.loadtxt(theory_file, usecols=(0, 2), unpack=True)[:, :lmax]
    cl_scaling = ell * (ell + 1) / (2 * np.pi)
    cl_tt = DlTT / cl_scaling 
    cl_tt[:2] = 0.0  # Set the first two values to zero for proper handling

    # Convert the power spectrum to a tensor
    cl_tt_tensor = torch.tensor(cl_tt, dtype=torch.float32)
    ell_tensor = torch.tensor(ell[:len(cl_tt)], dtype=torch.float32)

    # 2. Simulate a CMB full-sky realization
    alm = hp.synalm(cl_tt, lmax=lmax, new=True)
    cmb_true_map = hp.synfast(cl_tt, lmax=lmax-1)
    hp.mollview(cmb_true_map, title="Simulated CMB Temperature Map", unit="mK")
    save_plot(directory, "cmb_true_map")
    plt.close()
    #cmb_map_tensor = make_tensor(cmb_map) 

    # 3. Generate a foreground map
    fg_model = lambda l: 1e-3 * np.exp(-l / 1000)  # Example foreground model
    fg_map = make_CMB_FG_map(N, pix_size, lmax, fg_model, mode='Tensor')
    save_plot(directory, "fg_map")
    plt.close()

    # 4. Compute power spectra of the maps
    ell_array_cmb, cl_array_cmb = calculate_2d_spectrum(cmb_map_tensor, fg_map, delta_ell=10, ell_max=lmax, pix_size=pix_size, N=N, lib_mode='Tensor')

    # 5. Plot the results with cl_scaling as the prefactor
    plot_semilogy(ell_tensor, cl_array_cmb, prefactor=cl_scaling, title='CMB Power Spectrum', lib_mode='Tensor')
    save_plot(directory, "cmb_true_clTT")

    # Plot the CMB and FG maps
    #Plot_CMB_Map(cmb_map_tensor, c_min=-100, c_max=100, X_width=180, Y_width=180)
    Plot_CMB_Map(fg_map, c_min=-0.005, c_max=0.005, X_width=180, Y_width=180)
    

if __name__ == "__main__":
    import torch
    import camb
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib import cm

    main()