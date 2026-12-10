import numpyro
import numpyro.distributions as dist
import jax.numpy as jnp
import jax

from power_spectrum_prior import P_Matern, vpack_fft_values, pack_fft_values, unpack_fft_values, vunpack_fft_values
from functools import partial


def gauss_light(plate_name, param_name, n_gauss, sigma_lims, center_low=None, center_high=None):
    # Order in log-spaced sigma bins
    sigma_bins = jnp.logspace(
        jnp.log10(sigma_lims[0]),
        jnp.log10(sigma_lims[1]),
        n_gauss + 1
    )
    with numpyro.plate(f'{plate_name} - [{n_gauss}]', n_gauss):
        A = numpyro.sample(f'A_{param_name}', dist.LogUniform(0.00001, 10000))
        sigma = numpyro.sample(
            f'sigma_{param_name}',
            dist.LogUniform(sigma_bins[:-1], sigma_bins[1:])
        )
        with numpyro.plate(f'{plate_name} vectors - [2]', 2):
            e = numpyro.sample(f'e_{param_name}', dist.Normal(0, 0.1))
            if (center_low is not None) or (center_high is not None):
                center = numpyro.sample(
                    f'center_{param_name}',
                    dist.TruncatedNormal(0.0, 0.1, low=center_low, high=center_high)
                )
            else:
                center = numpyro.sample(f'center_{param_name}', dist.Normal(0.0, 0.5))
    amp = numpyro.deterministic(f'amp_{param_name}', A * sigma**2)
    return [{
        'amp': amp[i],
        'sigma': sigma[i],
        'e1': e[0][i],
        'e2': e[1][i],
        'center_x': center[0][i],
        'center_y': center[1][i],
    } for i in range(n_gauss)]


def params2kwargs_gauss_light(params, param_name, n_gauss, sigma_lims):
    # sigma = jnp.logspace(jnp.log10(sigma_lims[0]), jnp.log10(sigma_lims[1]), n_gauss)
    return [{
        'amp': params[f'amp_{param_name}'][i],
        # 'sigma': sigma[i],
        'sigma': params[f'sigma_{param_name}'][i],
        'e1': params[f'e_{param_name}'][0][i],
        'e2': params[f'e_{param_name}'][1][i],
        'center_x': params[f'center_{param_name}'][0][i],
        'center_y': params[f'center_{param_name}'][1][i]
    } for i in range(n_gauss)]


def gauss_light_no_center(plate_name, param_name, center):
    with numpyro.plate(f'{plate_name} - [1]', 1):
        A = numpyro.sample(f'A_{param_name}', dist.LogUniform(0.00001, 10000))
        sigma = numpyro.sample(f'sigma_{param_name}', dist.LogUniform(0.001, 100))
        with numpyro.plate(f'{plate_name} vectors - [2]', 2):
            e = numpyro.sample(f'e_{param_name}', dist.Normal(0, 0.1))
    amp = numpyro.deterministic(f'amp_{param_name}', A * sigma**2)
    return [{
        'amp': amp[0],
        'sigma': sigma[0],
        'e1': e[0][0],
        'e2': e[1][0],
        'center_x': center[0],
        'center_y': center[1]
    }]


def params2kwargs_gauss_light_no_center(params, param_name, center):
    return [{
        'amp': params[f'amp_{param_name}'][0],
        'sigma': params[f'sigma_{param_name}'][0],
        'e1': params[f'e_{param_name}'][0][0],
        'e2': params[f'e_{param_name}'][1][0],
        'center_x': center[0],
        'center_y': center[1]
    }]


def EPL_w_shear(plate_name, param_name):
    with numpyro.plate(f'{plate_name} scalers - [1]', 1):
        theta_E = numpyro.sample(f'theta_E_{param_name}', dist.Uniform(0.4, 2.0))
        # try regular normal dist?
        # gamma = numpyro.sample(f'gamma_{param_name}', dist.Normal(2.0, 1.0))
        gamma = numpyro.sample(f'gamma_{param_name}', dist.TruncatedNormal(2.0, 0.5, low=1, high=3))
        with numpyro.plate(f'{plate_name} vectors - [2]', 2):
            e_mass = numpyro.sample(f'e_{param_name}', dist.TruncatedNormal(0, 0.25, low=-0.3, high=0.3))
            center = numpyro.sample(f'center_{param_name}', dist.Normal(0.0, 0.2))
            # gamma_sheer = numpyro.sample(f'gamma_sheer_{param_name}', dist.Normal(0.0, 0.5))
            gamma_sheer = numpyro.sample(f'gamma_sheer_{param_name}', dist.Uniform(-0.2, 0.2))
    return [{
        'theta_E': theta_E[0],
        'gamma': gamma[0],
        'e1': e_mass[0],
        'e2': e_mass[1],
        'center_x': center[0],
        'center_y': center[1],
    }, {
        'gamma1': gamma_sheer[0],
        'gamma2': gamma_sheer[1],
        # 'ra_0': 0,
        # 'dec_0': 0
        'ra_0': center[0],
        'dec_0': center[1]
    }]


def params2kwargs_EPL_w_shear(params, param_name):
    return [{
        'theta_E': params[f'theta_E_{param_name}'][0],
        'gamma': params[f'gamma_{param_name}'][0],
        'e1': params[f'e_{param_name}'][0],
        'e2': params[f'e_{param_name}'][1],
        'center_x': params[f'center_{param_name}'][0],
        'center_y': params[f'center_{param_name}'][1],
    }, {
        'gamma1': params[f'gamma_sheer_{param_name}'][0],
        'gamma2': params[f'gamma_sheer_{param_name}'][1],
        'ra_0': params[f'center_{param_name}'][0],
        'dec_0': params[f'center_{param_name}'][1]
    }]


def matern_power_spectrum(
    plate_name,
    param_name,
    k,
    k_zero=None
):
    with numpyro.plate(f'{plate_name} power spectrum params - [1]', 1):
        n = numpyro.sample(f'n_{param_name}', TruncatedWedge(-1, 0.1, 4))
        sigma = numpyro.sample(f'sigma_{param_name}', dist.LogUniform(1e-5, 1))
        rho = numpyro.sample(f'rho_{param_name}', dist.LogNormal(2.1, 1.1))

    P = P_Matern(k, n[0], sigma[0], rho[0], k_zero=k_zero)
    scale = jnp.sqrt(P)

    ny, nx = scale.shape
    with numpyro.plate(f'{plate_name} fft y - [{ny}]', ny):
        with numpyro.plate(f'{plate_name} fft x - [{nx}]', nx):
            pixels_wn = numpyro.sample(
                f'pixels_wn_{param_name}',
                dist.Normal(0, 1)
            )

    pixels = numpyro.deterministic(
        f'pixels_{param_name}',
        jnp.fft.irfft2(
            pack_fft_values(pixels_wn * scale),
            s=scale.shape,
            norm='ortho'
        )
    )
    return {'pixels': pixels}


def params2kwargs_power_spectrum(params, param_name):
    return {
        'pixels': params[f'pixels_{param_name}']
    }


class Plateau(dist.Distribution):
    support = dist.constraints.positive

    def __init__(self, scale, a):
        self.a = a
        self.scale = scale
        super().__init__(batch_shape=jnp.shape(a), event_shape=())

    def sample(self, key, sample_shape=()):
        raise NotImplementedError

    def log_prob(self, value):
        p = 2 * self.a
        k = (p / (jnp.pi * self.scale)) * jnp.sin(jnp.pi / p)
        return jnp.log(k) - jnp.log(1 + jnp.power(value / self.scale, p))


class TruncatedWedge(dist.Distribution):
    def __init__(self, a, low, b):
        self.a = a
        self.b = b
        self.low = low
        batch_shape = jax.lax.broadcast_shapes(
            jnp.shape(a),
            jnp.shape(low),
            jnp.shape(b)
        )
        self._support = dist.constraints.interval(low, b)
        self.norm = (self.b - self.a)**2 - (self.low - self.a)**2
        super().__init__(batch_shape=batch_shape, event_shape=())

    @dist.constraints.dependent_property(is_discrete=False, event_dim=0)
    def support(self):
        return self._support

    def log_prob(self, value):
        return jnp.log(2) + jnp.log(value - self.a) - jnp.log(self.norm)

    def sample(self, key, sample_shape=()):
        shape = sample_shape + self.batch_shape
        u = jax.random.uniform(key, shape=shape, minval=0, maxval=1)
        return self.a + jnp.sqrt(self.norm * u + (self.low - self.a)**2)


class ScaleIrfft2Transform(dist.transforms.Transform):
    domain = dist.constraints.independent(dist.constraints.real, 2)
    codomain = dist.constraints.independent(dist.constraints.real, 2)

    def __init__(self, scale):
        self.scale = scale

    def __eq__(self, other):
        if not isinstance(other, ScaleIrfft2Transform):
            return False
        return jnp.array_equal(self.scale, other.scale)

    def __call__(self, x):
        x_scaled = self.scale * x
        if len(x_scaled.shape) > 2:
            packed_x = vpack_fft_values(x_scaled)
        else:
            packed_x = pack_fft_values(x_scaled)
        return jnp.fft.irfft2(
            packed_x,
            s=self.scale.shape,
            axes=(-2, -1),
            norm='ortho'
        )

    def _inverse(self, y):
        packed_x = jnp.fft.rfft2(
            y,
            s=self.scale.shape,
            axes=(-2, -1),
            norm='ortho'
        )
        if len(packed_x.shape) > 2:
            x_scaled = vunpack_fft_values(packed_x)
        else:
            x_scaled = unpack_fft_values(packed_x)
        return x_scaled / self.scale

    def forward_shape(self, shape):
        return jax.lax.broadcast_shapes(
            shape,
            getattr(self.scale, "shape", ())
        )

    def inverse_shape(self, shape):
        return jax.lax.broadcast_shapes(
            shape,
            getattr(self.scale, "shape", ())
        )

    def tree_flatten(self):
        return (self.scale,), (("scale",), dict())

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        return jnp.zeros_like(x)


def init_to_value_or_defer(site=None, values={}, defer=numpyro.infer.init_to_median):
    if site is None:
        return partial(init_to_value_or_defer, values=values)

    if site["type"] == "sample" and not site["is_observed"]:
        if site["name"] in values:
            return values[site["name"]]
        else:  # defer to default strategy
            return defer(site)
