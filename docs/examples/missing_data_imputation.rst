Missing Data Imputation
=======================

|Colab Badge|

.. |Colab Badge| image:: ../img/colab-badge.svg
    :target: https://colab.research.google.com/github/brendanhasz/probflow/blob/main/notebooks/MissingDataImputation.ipynb

.. include:: ../macros.hrst

Bayesian models allow for flexible and natural handling of missing data.  Essentially, you can treat your missing data as parameters to be learned by the model, alongside with all the other model parameters.  With a Bayesian model this means you can get not just estimates for your missing data, but also uncertainty intervals around their values.


.. code-block:: python3

    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    import tensorflow as tf
    from tensorflow_probability import distributions as tfd

    import probflow as pf

    sns.set_theme()
    tf.random.set_seed(42)
    rng = np.random.default_rng(seed=42)


Let's generate some data where 20% of the measurements are missing at random:

.. code-block:: python3

    # Data
    D = 4
    N = 1000
    mu_true = rng.normal(size=D)
    cov_true = tfd.WishartTriL(
        df=D,
        scale_tril=tf.linalg.cholesky(np.eye(D)),
    ).sample()
    y_true = rng.multivariate_normal(mu_true, cov_true, size=N)

.. code-block:: python3

    # Nan-out a proportion of entries in y randomly
    missing_proportion = 0.2
    missing_mask = rng.random(y_true.shape) < missing_proportion
    y = y_true.copy().astype("float32")
    y[missing_mask] = np.nan

    # Generate a missing data index matrix
    missing_ix = np.full_like(y, -1).astype("int32")
    missing_ix[np.isnan(y)] = np.arange(np.isnan(y).sum()).astype(int)

.. code-block:: python3

    # Plot data in each projection
    # Datapoints with a null value in one of the dimensions being plotted are in red
    # or if values in both dimensions are non-null, blue
    fig, ax = plt.subplots(D, D, figsize=(9, 9))
    for d1 in range(D):
        for d2 in range(D):
            nan_ix = np.any(np.isnan(y[:, [d1, d2]]), axis=1)
            ax[d1, d2].plot(y_true[~nan_ix, d1], y_true[~nan_ix, d2], ".", ms=3)
            ax[d1, d2].plot(y_true[nan_ix, d1], y_true[nan_ix, d2], "r.", ms=2)

            ax[d1, d2].set_xlabel(d1)
            ax[d1, d2].set_ylabel(d2)
    plt.tight_layout()
    plt.show()

.. image:: img/missing_data_imputation/output_1.png
   :width: 99%
   :align: center

Even though only 20% of the individual measurements are missing, if we were to fit a model on only complete data (i.e., datapoints with a non-missing measurement in all dimensions), then we would need to drop rows with *any* missing data - this would result in fitting a model on only 40% of our data!  This problem gets worse the more dimensions your data has.

.. code-block:: python3

    # Proportion of rows with any missing data
    np.any(np.isnan(y), axis=1).mean()

To model the missing data in a Bayesian model, we will model the missing data entries in our data :math:`x` as latent parameters, :math:`z`.  During inference we can "replace" missing data values with their modeled latent parameter value:

.. math::

    y_i = \begin{cases}
    z_i & \text{if } x_i \text{ is missing} \\
    x_i & \text{otherwise}
    \end{cases}

Then, we can model the data as being drawn from a multivariate normal distribution (which is actually how we generated the fake dataset above):

.. math::

    \mathbf{y} \sim \text{MultivariateNormal}(\boldsymbol{\mu}, \boldsymbol{\Sigma})

Where :math:`\mathbf{y}` is each of our :math:`D`-dimensional datapoints (after filling in missing data with value from their corresponding latent parameters in :math:`z`), :math:`\boldsymbol{\mu}` is the mean of the data in each dimension, and :math:`\boldsymbol{\Sigma}` is the covariance of the data.  Note that this approach is only valid when you have data missing completely at random, or when you think the missingness mechanism is ignorable.

To create this model with ProbFlow, we'll have the ``__call__`` method of the model return the multivariate normal distribution specified by the :math:`\boldsymbol{\mu}` and :math:`\boldsymbol{\Sigma}` parameters.  Up to here this is essentially the same model as in the "Fitting a Normal Distribution" multivariate example.

However, we want to also model the missing values as latent parameters.  To do this, we will add a ``z`` parameter vector in the ``__init__`` method, and also customize the ``log_likelihood`` method of our model class.  By default ProbFlow calculates the log probability as the log probability of the data according to the distribution returned by the ``__call__`` method - but that won't work here because our data has null/missing values!  So before calculating the log prob w.r.t. that MVN distribution, we need to fill in the missing values with the latent parameter posterior samples.

.. code-block:: python3

    class MissingDataModel(pf.Model):
        def __init__(self, d: int, n_missing: int):
            self.mu = pf.Parameter(shape=d)
            self.cov = pf.WishartParameter(d=d)
            self.z = pf.Parameter(shape=n_missing, prior=pf.Normal(0, 20))

        def __call__(self):
            return pf.MultivariateNormal(
                loc=self.mu(),
                cov=self.cov(),
            )

        def log_likelihood(self, missing_ix, y):
            """Compute the log likelihood for the missing data imputation model.

            This method treats what is usually the x parameter as the missing data
            index matrix, and y as the data matrix.  The missing data matrix is the same
            size as y, but when an element has a >=0 value, that value is the ID of the
            missing data element)

            E.g.:

            y = [
                [0, NaN, 2],
                [3, 4, NaN],
                [NaN, 7, NaN],
            ]

            missing_ix = [
                [-1, 0, -1],
                [-1, -1, 1],
                [2, -1, 3],
            ]
            """
            # For missing data, sample from imputed data latent posteriors
            missing_mask = missing_ix >= 0
            safe_unobs_ix = tf.where(missing_mask, missing_ix, 0)
            unobs_y = self.z[safe_unobs_ix]

            # Combine observed and imputed data
            combined_x = tf.where(missing_mask, unobs_y, y)

            # Calculate log likelihood of observed + imputed data
            # w.r.t. underlying multivariate normal model
            log_likelihoods = self().log_prob(combined_x)
            return tf.reduce_sum(log_likelihoods)

Then, we can fit the model to our data with missing values:

.. code-block:: python3

    # Create and fit the missing data model
    mice_model = MissingDataModel(
        d=D,
        n_missing=int(np.isnan(y).sum()),
    )
    mice_model.fit(
        missing_ix,
        y,
        batch_size=500,
        epochs=2000,
        callbacks=[pf.LearningRateAnnealer(epochs=2000, lr_start=0.07)],
    )

The model is able to recover the mean and covariance parameters used to generate the data, despite the missing data:

.. code-block:: python3

    # Plot mu posteriors vs true values
    mice_model.mu.posterior_plot(ci=0.8)
    for i in range(D):
        plt.axvline(
            mu_true[i],
            linestyle="--",
            color=sns.color_palette()[i],
            label=f"True {i}",
        )
    plt.legend(loc="upper right")
    plt.xlabel("Mean parameter posteriors")
    plt.show()

.. image:: img/missing_data_imputation/output_2.png
   :width: 70%
   :align: center

.. code-block:: python3

    # Generate posterior samples of covariance matrix
    cov_samples = mice_model.cov.posterior_sample(n=1000)

    # Plot posterior for each element of correlation matrix vs true value
    plt.figure(figsize=(10, 8))
    for d1 in range(D):
        for d2 in range(D):
            plt.subplot(D, D, d1 * D + d2 + 1)
            if d1 == d2:
                xlabel = f"{d1} variance"
            else:
                xlabel = f"{d1} x {d2} covariance"
            pf.utils.plotting.plot_dist(
                cov_samples[:, d1, d2], xlabel=xlabel, ci=0.9
            )
            plt.axvline(
                cov_true[d1, d2], linestyle="--", color=sns.color_palette()[0]
            )
            if d1 == d2:
                plt.xlim(0, 5)
            else:
                plt.xlim(-4, 4)
            if d1 == 0 and d2 == 1:
                plt.title("Covariance Matrix Posteriors vs true values")
    plt.tight_layout()
    plt.show()

.. image:: img/missing_data_imputation/output_3.png
   :width: 99%
   :align: center

Most importantly, we can use the model to generate predictions for our missing datapoints!  Because we modeled each missing data value with a latent parameter, we can take the mean of each parameter's posterior as our estimate.  Note that the values are "shrunk" towards 0 relative to their true values becauase of the priors we chose (less restrictive priors display less shrinkage).

.. code-block:: python3

    # Generate estimates for each missing data value
    # using the mean of its latent parameter posterior distribtuion
    z_means = mice_model.z.posterior_mean()

    # Plot "true" missing values vs model-estimated values
    plt.plot(y_true[np.isnan(y)], z_means, ".")
    plt.plot([-5, 5], [-5, 5], "k--")
    plt.xlabel("True value")
    plt.ylabel("Estimated value")
    plt.show()

.. image:: img/missing_data_imputation/output_4.png
   :width: 70%
   :align: center

And, because this is a Bayesian model, we also have the posteriors for each missing datapoint:

.. code-block:: python3

    # Generate posterior samples of missing data
    z_samples = mice_model.z.posterior_sample(n=1000)

    # Plot some "true" missing values against their posteriors
    n_examples = 10
    plt.figure(figsize=(6.4, 10))
    for i in range(n_examples):
        plt.subplot(n_examples, 1, i + 1)
        pf.utils.plotting.plot_dist(z_samples[:, i], ci=0.9)
        plt.axvline(
            y_true[np.isnan(y)][i], linestyle="--", color=sns.color_palette()[0]
        )
        plt.xlim(-5, 5)
        plt.ylabel(i)
    plt.tight_layout()
    plt.show()

.. image:: img/missing_data_imputation/output_5.png
   :width: 70%
   :align: center
