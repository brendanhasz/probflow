Fitting a Normal Distribution
=============================

|Colab Badge|

.. |Colab Badge| image:: ../img/colab-badge.svg
    :target: https://colab.research.google.com/github/brendanhasz/probflow/blob/main/notebooks/FittingANormalDistribution.ipynb

.. include:: ../macros.hrst


.. admonition:: TLDR

    Fitting data with a single dimension:

    .. code-block:: python3

        class NormalFit(pf.Model):
            def __init__(self):
                self.mu = pf.Parameter(name="mu")
                self.sigma = pf.ScaleParameter(name="sigma")

            def __call__(self):
                return pf.Normal(self.mu(), self.sigma())

        # x is data array of shape (N,)
        model = NormalFit()
        model.fit(x)

    Fitting a multivariate normal distribution to data with multiple dimensions:

    .. code-block:: python3

        class MVNormalFit(pf.Model):

            def __init__(self, d: int):
                self.mu = pf.Parameter(shape=d)
                self.cov = pf.WishartParameter(d=d)

            def __call__(self):
                return pf.MultivariateNormal(
                    loc=self.mu(),
                    cov=self.cov(),
                )

        # x is data array of shape (N, d)
        model = MVNormalFit(d=x.shape[1])
        model.fit(x)


.. code-block:: python3

    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    import tensorflow as tf
    from tensorflow_probability import distributions as tfd

    import probflow as pf

    rng = np.random.default_rng(seed=12345)
    randn = lambda *s: rng.normal(size=s).astype("float32")

    sns.set_theme()


Fitting a Univariate Normal Distribution
----------------------------------------

Like the Bayesian correlation, fitting a distribution to data can be considered a simple form of generative model. Let's generate some data sampled from a Normal distribution:


.. code-block:: python3

    mu_true = 2
    sigma_true = 0.7
    N = 1000
    x = mu_true + sigma_true * randn(N)

    plt.hist(x)
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_1.png
   :width: 70%
   :align: center


To fit a Normal distribution to this data with ProbFlow, we can create a simple model, where the distribution's mean and standard deviation are parameters which we fit.

.. code-block:: python3

    class NormalFit(pf.Model):
        def __init__(self):
            self.mu = pf.Parameter(name="mu")
            self.sigma = pf.ScaleParameter(name="sigma")

        def __call__(self):
            return pf.Normal(self.mu(), self.sigma())


Then we can fit it to our data:

.. code-block:: python3

    model = NormalFit()
    model.fit(x)


The fit recovers the data's true mean and standard deviation:

.. code-block:: python3

    # Plot posteriors vs values we used to generate data
    plt.figure()
    plt.subplot(2, 1, 1)
    model.mu.posterior_plot(ci=0.8)
    plt.axvline(mu_true, linestyle="--")
    plt.subplot(2, 1, 2)
    model.sigma.posterior_plot(ci=0.8)
    plt.axvline(sigma_true, linestyle="--")
    plt.tight_layout()
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_2.png
   :width: 70%
   :align: center


Fitting a Multivariate Normal Distribution
------------------------------------------

Fitting a multivariate normal distribution is more complicated, because one usually would want to model the covariance between dimensions.

Let's generate some data which displays some nonzero correlations.

.. code-block:: python3

    # Data
    D = 3
    N = 1000
    mu_true = randn(3)
    cov_true = (
        tfd.WishartTriL(
            df=9,
            scale_tril=tf.linalg.cholesky(
                1 / 9 * np.array([[1, 0.8, -0.3], [0.8, 1, 0], [-0.3, 0, 1]])
            ),
        )
        .sample()
        .numpy()
        .astype("float32")
    )
    y = rng.multivariate_normal(mu_true, cov_true, size=N).astype("float32")


This is the true covariance matrix; note that the off-diagonal elements are nonzero:

.. code-block:: python3

    cov_true

.. code-block:: pycon

    array([[ 0.918,  0.277, -0.088],
           [ 0.277,  1.341, -0.067],
           [-0.088, -0.067,  0.841]], dtype=float32)


Which leads to data which displays correlations, more among some variables and less, or negative, correlations among others:

.. code-block:: python3

    # Plot data in each projection
    fig, ax = plt.subplots(D, D, figsize=(9, 9))
    for d1 in range(D):
        for d2 in range(D):
            ax[d1, d2].plot(y[:, d1], y[:, d2], ".")
            ax[d1, d2].set_xlabel(d1)
            ax[d1, d2].set_ylabel(d2)
    plt.tight_layout()
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_3.png
   :width: 99%
   :align: center


There are a few options for how to fit this data with ProbFlow. We'll walk through each in order from less expressive and/or more complicated to the easiest solution. Our options are:

1. Don't bother modeling the covariance
2. Build the covariance matrix using a ``CorrelationMatrixParameter`` and a vector of ``ScaleParameter`` objects
3. Just use a ``WishartParameter``


1) Don't Bother Modeling the Covariance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

We could of course ignore the covariance and only model the per-dimension variance vector :math:`\boldsymbol{\sigma}`, i.e.,

.. math::

    \mathbf{X} \sim \text{MultivariateNormal}(\boldsymbol{\mu}=\boldsymbol{\mu}, ~ \mathbf{\Sigma} = \text{diag}(\boldsymbol{\sigma}))

.. code-block:: python3

    class MVNormalFitNoCovariance(pf.Model):
        def __init__(self, d: int):
            self.mu = pf.Parameter(shape=d, name="mu")
            self.sigma = pf.ScaleParameter(shape=d, name="sigma")

        def __call__(self):
            return pf.MultivariateNormal(
                loc=self.mu(),
                cov=tf.linalg.diag(self.sigma()),
            )

.. code-block:: python3

    # Create and fit the model
    model = MVNormalFitNoCovariance(d=y.shape[1])
    model.fit(
        y,
        batch_size=250,
        epochs=400,
        callbacks=[pf.LearningRateAnnealer(epochs=400, lr_start=0.07)],
    )


This simple model is able to successfully recover the mean:

.. code-block:: python3

    # Plot mu posteriors vs true values
    model.mu.posterior_plot(ci=0.8)
    for i in range(3):
        plt.axvline(
            mu_true[i],
            linestyle="--",
            color=sns.color_palette()[i],
            label=f"True {i}",
        )
    plt.legend(loc="upper right")
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_4.png
   :width: 70%
   :align: center


And per-dimension standard deviation:

.. code-block:: python3

    # Plot sigma posteriors vs true values
    model.sigma.posterior_plot(ci=0.8)
    for i in range(3):
        plt.axvline(
            cov_true[i, i],
            linestyle="--",
            color=sns.color_palette()[i],
            label=f"True {i}",
        )
    plt.legend(loc="upper right")
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_5.png
   :width: 70%
   :align: center


However, this model is not expressive enough to recover the covariance between variables! Blue dots in the plot below are datapoints, and orange contour lines are posterior predictive distributions. Note that the strong correlation between :math:`X_0` and :math:`X_1` is not captured by the model.

.. code-block:: python3

    # Generate posterior predictive samples
    pp_samples = model.predictive_sample(n=1000)

    # Plot data in each projection
    fig, ax = plt.subplots(D, D, figsize=(9, 9))
    for d1 in range(D):
        for d2 in range(D):
            if d1 != d2:
                ax[d1, d2].plot(y[:, d1], y[:, d2], ".")
                sns.kdeplot(
                    x=pp_samples[:, d1], y=pp_samples[:, d2], ax=ax[d1, d2]
                )
                ax[d1, d2].set_xlabel(d1)
                ax[d1, d2].set_ylabel(d2)
    plt.tight_layout()
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_6.png
   :width: 99%
   :align: center


2) Using CorrelationMatrixParameter and ScaleParameter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Another approach is to use ``CorrelationMatrixParameter`` to model the correlation matrix :math:`\mathbf{R}`, and combine it with a vector of ``ScaleParameter`` objects :math:`\boldsymbol{\sigma}` containing the per-dimension standard deviations.

With

.. math::

    \mathbf{D} = \text{diag}(\boldsymbol{\sigma})

then

.. math::

    \mathbf{X} \sim \text{MultivariateNormal}(\boldsymbol{\mu}=\boldsymbol{\mu}, ~ \mathbf{\Sigma} = \mathbf{D} \mathbf{R} \mathbf{D})

.. code-block:: python3

    class MVNormalFitCorrelationAndScale(pf.Model):
        def __init__(self, d: int):
            self.mu = pf.Parameter(shape=d)
            self.R = pf.CorrelationMatrixParameter(d=d)
            self.sigma = pf.ScaleParameter(shape=d)

        def __call__(self):
            D = tf.linalg.diag(self.sigma())
            return pf.MultivariateNormal(
                loc=self.mu(),
                cov=D @ self.R() @ D,
            )

.. code-block:: python3

    # Create and fit the model
    model = MVNormalFitCorrelationAndScale(d=y.shape[1])
    model.fit(
        y,
        batch_size=250,
        epochs=2000,
        callbacks=[pf.LearningRateAnnealer(epochs=2000, lr_start=0.07)],
    )

    # Checking to make sure we converged...
    model.plot_elbo()

.. image:: img/fitting_a_normal_distribution/output_7.png
   :width: 70%
   :align: center


.. code-block:: python3

    # Plot mu posteriors vs true values
    model.mu.posterior_plot(ci=0.8)
    for i in range(3):
        plt.axvline(
            mu_true[i],
            linestyle="--",
            color=sns.color_palette()[i],
            label=f"True {i}",
        )
    plt.legend(loc="upper right")
    plt.xlabel("mu")
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_8.png
   :width: 70%
   :align: center


.. code-block:: python3

    # Generate posterior samples of the modeled covariance matrix
    R_samples = model.R.posterior_sample(n=1000)
    sigma_samples = model.sigma.posterior_sample(n=1000)
    D_samples = sigma_samples[..., None] * np.eye(sigma_samples.shape[-1])
    cov_samples = D_samples @ R_samples @ D_samples

    # Plot posterior for each element of covariance matrix vs true value
    plt.figure(figsize=(10, 8))
    for d1 in range(D):
        for d2 in range(D):
            plt.subplot(D, D, d1 * D + d2 + 1)
            if d1 == d2:
                xlabel = f"{d1} variance"
            else:
                xlabel = f"{d1} x {d2} covariance"
            pf.utils.plotting.plot_dist(
                cov_samples[:, d1, d2], xlabel=xlabel, ci=0.8
            )
            plt.axvline(
                cov_true[d1, d2], linestyle="--", color=sns.color_palette()[0]
            )
            if d1 == d2:
                plt.xlim(0, 5)
            else:
                plt.xlim(-2, 2)
    plt.tight_layout()
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_9.png
   :width: 99%
   :align: center


Resulting in posterior predictive samples which correctly capture the covariance present in the data:

.. code-block:: python3

    # Generate posterior predictive samples
    pp_samples = model.predictive_sample(n=10_000)

    # Plot data in each projection
    fig, ax = plt.subplots(D, D, figsize=(9, 9))
    for d1 in range(D):
        for d2 in range(D):
            if d1 != d2:
                ax[d1, d2].plot(y[:, d1], y[:, d2], ".")
                sns.kdeplot(
                    x=pp_samples[:, d1], y=pp_samples[:, d2], ax=ax[d1, d2]
                )
                ax[d1, d2].set_xlabel(d1)
                ax[d1, d2].set_ylabel(d2)
    plt.tight_layout()
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_10.png
   :width: 99%
   :align: center


3) Using a WishartParameter
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The simplest solution is to use a ``WishartParameter``, which uses a Wishart distribution for both its prior and variational posterior distributions. A Wishart distribution is a distribution over covariance matrices, where diagonal elements are variances in each dimension and off-diagonal elements are covariances, rather than correlation matrices, whose diagonal elements are 1 and off-diagonal elements are correlations from -1 to 1. This makes the ProbFlow model required to fit a multivariate Normal much simpler:

.. code-block:: python3

    class MVNormalFitWishart(pf.Model):
        def __init__(self, d: int):
            self.mu = pf.Parameter(shape=d)
            self.cov = pf.WishartParameter(d=d)

        def __call__(self):
            return pf.MultivariateNormal(
                loc=self.mu(),
                cov=self.cov(),
            )

.. code-block:: python3

    # Create and fit the model
    model = MVNormalFitWishart(d=y.shape[1])
    model.fit(
        y,
        batch_size=250,
        epochs=1000,
        callbacks=[pf.LearningRateAnnealer(epochs=1000, lr_start=0.07)],
    )

    # Checking to make sure we converged...
    model.plot_elbo()

.. image:: img/fitting_a_normal_distribution/output_11.png
   :width: 70%
   :align: center


Again, each dimension's mean is fitted well:

.. code-block:: python3

    # Plot mu posteriors vs true values
    model.mu.posterior_plot(ci=0.8)
    for i in range(3):
        plt.axvline(
            mu_true[i],
            linestyle="--",
            color=sns.color_palette()[i],
            label=f"True {i}",
        )
    plt.legend(loc="upper right")
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_12.png
   :width: 70%
   :align: center


As is each per-dimension variance and cross-dimension covariance:

.. code-block:: python3

    # Generate posterior samples of covariance matrix
    cov_samples = model.cov.posterior_sample(n=1000)

    # Plot posterior for each element of covariance matrix vs true value
    plt.figure(figsize=(10, 8))
    for d1 in range(D):
        for d2 in range(D):
            plt.subplot(D, D, d1 * D + d2 + 1)
            if d1 == d2:
                xlabel = f"{d1} variance"
            else:
                xlabel = f"{d1} x {d2} covariance"
            pf.utils.plotting.plot_dist(
                cov_samples[:, d1, d2], xlabel=xlabel, ci=0.8
            )
            plt.axvline(
                cov_true[d1, d2], linestyle="--", color=sns.color_palette()[0]
            )
            if d1 == d2:
                plt.xlim(0, 5)
            else:
                plt.xlim(-2, 2)
            if d1 == 0 and d2 == 1:
                plt.title("Covariance Matrix Posteriors vs true values")
    plt.tight_layout()
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_13.png
   :width: 99%
   :align: center


Again resulting in a posterior predictive which captures the covariance:

.. code-block:: python3

    # Generate posterior predictive samples
    pp_samples = model.predictive_sample(n=10_000)

    # Plot data in each projection
    fig, ax = plt.subplots(D, D, figsize=(9, 9))
    for d1 in range(D):
        for d2 in range(D):
            if d1 != d2:
                ax[d1, d2].plot(y[:, d1], y[:, d2], ".")
                sns.kdeplot(
                    x=pp_samples[:, d1], y=pp_samples[:, d2], ax=ax[d1, d2]
                )
                ax[d1, d2].set_xlabel(d1)
                ax[d1, d2].set_ylabel(d2)
    plt.tight_layout()
    plt.show()

.. image:: img/fitting_a_normal_distribution/output_14.png
   :width: 99%
   :align: center
