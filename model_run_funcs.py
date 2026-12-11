import jax
import jax.numpy as jnp
from astropy.io import fits
import numpy as np
import scipy
import matplotlib.pyplot as plt
from matplotlib import colors as colors
import joblib
import h5py
import optax
from herculens.Instrument.noise import Noise
from herculens.Instrument.psf import PSF

import numpyro.infer as infer
import numpyro.infer.autoguide as autoguide
from numpyro.handlers import condition

from herculens_import import *
from svi_utils import split_scheduler, plot_loss


def run_svi_stage1(data, model, rng_key_, num_chains, max_iterations, save_result=False):
    init_fun = infer.init_to_median(num_samples=25)
    guide = autoguide.AutoLowRankMultivariateNormal(model,init_loc_fn=init_fun)
    scheduler = split_scheduler(max_iterations, init_value=0.01, transition_steps=[200, 10])

    optim = optax.adabelief(learning_rate=scheduler)
    loss = infer.TraceMeanField_ELBO(num_particles=1)
    svi = infer.SVI(model, guide, optim, loss)

    @jax.vmap
    def map_svi(key):
        return svi.run(key, max_iterations, data, progress_bar=False, stable_update=True,)

    svi_keys = jax.random.split(rng_key_, num_chains)
    multi_svi_results = map_svi(svi_keys)

    multi_svi_median = guide.median(multi_svi_results.params)

    _, ax = plt.subplots(figsize=(15, 3.5))
    axins = ax.inset_axes([0.3, 0.5, 0.64, 0.45])
    for losses in multi_svi_results.losses:
        _ = plot_loss(losses, max_iterations, ax=ax, axins=axins, alpha=0.25)

    sorted_indx = multi_svi_results.losses[:, -1000:].mean(axis=1).argsort()
    best_i = int(sorted_indx[0])
    best_ins = sorted_indx[:int(num_chains)]

    if save_result:
        f = open('./result/svi_results.txt', 'wb')
        joblib.dump([multi_svi_median, best_i], f)
        f.close()

    return multi_svi_median, best_i, best_ins

def fit_source_power_spectrum(lens_image, multi_svi_median_herc, source_grid_scale, pixel_grid_shape, rng_key_, num_chains):
    @partial(jax.vmap, in_axes=[0, None])
    def get_image(idx, N):
        i1, _ = pixelize_plane(lens_image, get_value_from_index(multi_svi_median_herc, idx), pixel_grid_shape, source_grid_scale=source_grid_scale, N=N)
        return i1
    orig_source_1 = get_image(jnp.arange(num_chains), 0)

    ps_keys = jax.random.split(rng_key_, num_chains)
    ps_fits_1 = source_power_spectrum(orig_source_1, ps_keys)
    ps_fits_s1 = {f'{k}_s1': v for k, v in ps_fits_1.items()}

    return ps_fits_s1

def run_svi_stage2(data, model_pixel_full, multi_svi_median_pixelated, best_i, k_grid_s1, rng_key_, num_chains, max_iterations, save_result=False, best_ins=None):
    init_fun = init_to_value_or_defer(values=get_value_from_index(multi_svi_median_pixelated, best_i))
    guide_pixel = autoguide.AutoLowRankMultivariateNormal(model_pixel_full, init_loc_fn=init_fun ,init_scale=0.01)

    scheduler = split_scheduler(max_iterations,init_value=0.001,transition_steps=[200, 10])
    optim = optax.adabelief(learning_rate=scheduler)
    loss = infer.TraceMeanField_ELBO()

    svi_pixel = infer.SVI(model_pixel_full, guide_pixel, optim, loss)

    @jax.vmap
    def map_svi_pixel(key, i):
        init_fun = init_to_value_or_defer(values=get_value_from_index(multi_svi_median_pixelated, i))
        #init_fun = init_to_value_or_defer()
        guide_pixel.init_loc_fn = init_fun
        svi_pixel = infer.SVI(model_pixel_full, guide_pixel, optim, loss)
        return svi_pixel.run(key, max_iterations, data, k_grid_s1, conjugate_point_prior=False, progress_bar=False, stable_update=True)

    if best_ins==None:
        use_ins = jnp.arange(num_chains)
    else:
        use_ins = best_ins[:num_chains]
    
    svi_keys = jax.random.split(rng_key_, num_chains)
    multi_svi_pixel_results = map_svi_pixel(svi_keys, use_ins)
    
    multi_svi_pixel_median = guide_pixel.median(multi_svi_pixel_results.params)
    
    _, ax = plt.subplots(figsize=(15, 3.5))
    axins = ax.inset_axes([0.3, 0.5, 0.64, 0.45])
    
    for losses in multi_svi_pixel_results.losses:
        _ = plot_loss(losses, max_iterations, ax=ax, axins=axins, alpha=0.25)

    sorted_indx = multi_svi_pixel_results.losses[:, -1000:].mean(axis=1).argsort()
    best_i = int(sorted_indx[0])
    best_ins = sorted_indx[:4]

    if save_result:
        f = open('./result/svi_pixel_results_with_lens_light.txt', 'wb')
        joblib.dump([multi_svi_pixel_median, best_i], f)
        f.close()

    return multi_svi_pixel_median, best_i, multi_svi_pixel_results, guide_pixel, best_ins