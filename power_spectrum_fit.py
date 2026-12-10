import numpyro
import numpyro.distributions as dist
import numpyro.infer as infer
import numpyro.infer.autoguide as autoguide
import optax

from power_spectrum_prior import K_grid
from model_components import matern_power_spectrum
from svi_utils import split_scheduler


def power_spectrum_model(image, noise, k_values, k_zero=None):
    ny, nx = image.shape
    source = matern_power_spectrum(
        'Source grid',
        'source_grid',
        k_values,
        k_zero=k_zero
    )
    with numpyro.plate(f'data 1 - [{nx}]', nx):
        with numpyro.plate(f'data 2 - [{ny}]', ny):
            numpyro.sample('obs', dist.Normal(source['pixels'], noise), obs=image)


def fit_power_spectrum(
    rng_key_,
    image,
    max_iterations=20000,
    init_learning_rate=0.1,
    transition_steps=[50, 10],
    progress_bar=False,
    noise=0.5,
    k_zero=None,
):
    init_fun = infer.init_to_median()
    image_guide = autoguide.AutoDiagonalNormal(
        power_spectrum_model,
        init_loc_fn=init_fun
    )

    k_image = K_grid(image.shape)

    scheduler = split_scheduler(
        max_iterations,
        init_value=init_learning_rate,
        transition_steps=transition_steps
    )
    optim = optax.adabelief(learning_rate=scheduler)
    loss = infer.TraceMeanField_ELBO()

    svi_image = infer.SVI(
        power_spectrum_model,
        image_guide,
        optim,
        loss
    )

    svi_image_result = svi_image.run(
        rng_key_,
        max_iterations,
        image,
        noise,
        k_image.k,
        k_zero=k_zero,
        progress_bar=progress_bar,
        stable_update=True
    )

    source_map = image_guide.median(svi_image_result.params)
    return svi_image_result, source_map
