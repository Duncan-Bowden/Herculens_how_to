import optax
import matplotlib.pyplot as plt
import numpy as np


def split_scheduler(
    max_iterations,
    init_value=0.1,
    decay_rates=[0.99, 0.99],
    transition_steps=[50, 10],
    boundary=0.5
):
    boundary = int(max_iterations * boundary)

    scheduler1 = optax.exponential_decay(
        init_value=init_value,
        decay_rate=decay_rates[0],
        transition_steps=transition_steps[0]
    )

    scheduler2 = optax.exponential_decay(
        init_value=scheduler1(boundary),
        decay_rate=decay_rates[1],
        transition_steps=transition_steps[1]
    )

    return optax.join_schedules(
        [scheduler1, scheduler2],
        boundaries=[boundary]
    )


def plot_loss(losses, max_iterations, ax=None, axins=None, inset=True, **kwargs):
    if ax is None:
        _, ax = plt.subplots(figsize=(15, 3.5))
    ax.plot(losses, **kwargs)
    ax.set_yscale('asinh')

    if (inset) and (axins is None):
        axins = ax.inset_axes([0.3, 0.5, 0.64, 0.45])
    N_end = max_iterations // 3
    x_plot = np.linspace(max_iterations - N_end, max_iterations, N_end)
    if inset:
        axins.plot(x_plot, losses[max_iterations - N_end:], **kwargs)
        ax.indicate_inset_zoom(axins, edgecolor='k')
    return ax
