Bayesian Correlation
====================

|Colab Badge|

.. |Colab Badge| image:: ../img/colab-badge.svg
    :target: https://colab.research.google.com/github/brendanhasz/probflow/blob/main/notebooks/BayesianCorrelation.ipynb

.. include:: ../macros.hrst


.. admonition:: TLDR

    Bivariate correlation (Pearson's :math:`\rho`):

    .. code-block:: python3

        class BayesianCorrelation(pf.Model):
            def __init__(self):
                self.rho = pf.BoundedParameter(min=-1, max=1, name="rho")

            def __call__(self):
                cov = tf.eye(2) + self.rho() * tf.abs(tf.eye(2) - 1)
                return pf.MultivariateNormal(tf.zeros([2]), cov)
                
        # x is data array of shape (N, 2)
        model = BayesianCorrelation()
        model.fit(x)

    Fitting a multivariate correlation:

    .. code-block:: python3

        class BayesianCorrelationMultivariate(pf.Model):
            def __init__(self, d: int):
                self.mu = tf.zeros([d])
                self.R = pf.CorrelationMatrixParameter(d=d)

            def __call__(self):
                return pf.MultivariateNormal(self.mu, self.R())

        # x is data array of shape (N, d)
        model = BayesianCorrelationMultivariate(d=x.shape[1])
        model.fit(x)

.. code-block:: python3

    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    import tensorflow as tf

    import probflow as pf

    rng = np.random.default_rng(seed=3)
    randn = lambda *s: rng.normal(size=s).astype("float32")

    sns.set_theme()


Bivariate Correlation
---------------------

The `Pearson correlation coefficient <https://en.wikipedia.org/wiki/Pearson_correlation_coefficient>`_, :math:`\rho`, between two variables is the value that you need to multiply the individual variances of those variables to get the covariance between the two:

.. math::

    \rho_{x,y} = \frac{\text{cov}(x,y)}{\text{var}(x)\text{var}(y)}

To model a correlation probabilistically, we can model our datapoints as being drawn from a multivariate normal distribution, with mean 0 and covariance matrix :math:`\Sigma`. The correlation coefficient is reflected in the off-diagonal elements of the correlation matrix (we'll just assume the data is normalized such that all the diagonal elements are 1).

.. image:: img/correlation/covariance.svg
   :width: 99%
   :align: center

This is because (according to the definition of the correlation coefficient), the covariance matrix can be expressed using only the per-variable variances and the correlation coefficient:

.. math::

    \Sigma =
    \begin{bmatrix}
       \text{var}(x) & \text{cov}(x, y) \\
       \text{cov}(x,y) & \text{var}(y)\\
    \end{bmatrix} =
    \begin{bmatrix}
       \text{var}(x) & \rho ~ \text{var}(x) \text{var}(y) \\
       \rho ~ \text{var}(x) \text{var}(y) & \text{var}(y)\\
    \end{bmatrix}

Or, if we assume the input has been `standardized <https://en.wikipedia.org/wiki/Standard_score>`_:

.. math::

    \Sigma =
    \begin{bmatrix}
       1 & \rho \\
       \rho & 1 \\
    \end{bmatrix}

So, basically what we're doing is optimizing the correlation coefficient such that it gives us a Gaussian distribution which best fits the data points.

This is our first example of a `generative model <https://en.wikipedia.org/wiki/Generative_model>`_, where we're not trying to predict :math:`y` given :math:`x` per se. Instead, we're interested in the data-generating distribution itself, from which the correlation coefficient can be derived. With this type of generative model, we'll treat all the data as the dependent variable, and so our ``__call__`` method will have no input. The only thing predicting the distribution of the data is the model and its parameters.

Here is a ProbFlow model for modeling a correlation between two standardized variables. The model's only parameter is :math:`\rho`, the correlation coefficient.

.. code-block:: python3

    class BayesianCorrelation(pf.Model):
        def __init__(self):
            self.rho = pf.BoundedParameter(min=-1, max=1, name="rho")

        def __call__(self):
            cov = tf.eye(2) + self.rho() * tf.abs(tf.eye(2) - 1)
            return pf.MultivariateNormal(tf.zeros([2]), cov)


Let's generate some uncorrelated data.

.. code-block:: python3

    N = 100
    X = randn(N, 2)
    plt.plot(X[:, 0], X[:, 1], ".")
    plt.show()

.. image:: img/correlation/correlation1.png
   :width: 70%
   :align: center


If we fit the model on some data which is uncorrelated, we can see that the posterior distribution for the correlation coefficient :math:`\rho` is centered around 0:

.. code-block:: python3

    model = BayesianCorrelation()
    model.fit(X, lr=0.1)
    model.posterior_plot(ci=0.95, style="hist")

.. image:: img/correlation/correlation2.png
   :width: 70%
   :align: center


On the other hand, if we fit the model to some data which is highly correlated,

.. code-block:: python3

    X[:, 1] = X[:, 0] + 0.2 * randn(N)
    plt.plot(X[:, 0], X[:, 1], ".")

.. image:: img/correlation/correlation3.png
   :width: 70%
   :align: center


Then the posterior distribution for the correlation coefficient :math:`\rho` is considerably closer to 1:

.. code-block:: python3

    model = BayesianCorrelation()
    model.fit(X, lr=0.1)
    model.posterior_plot(ci=0.95, style="hist")

.. image:: img/correlation/correlation4.png
   :width: 70%
   :align: center


Conversely, if we generate negatively correlated data,

.. code-block:: python3

    X[:, 1] = -X[:, 0] + 0.2 * randn(N)
    plt.plot(X[:, 0], X[:, 1], ".")
    plt.show()

.. image:: img/correlation/correlation5.png
   :width: 70%
   :align: center


The model recovers the negative correlation coefficient:

.. code-block:: python3

    model = BayesianCorrelation()
    model.fit(X, lr=0.1)
    model.posterior_plot(ci=0.95, style="hist")

.. image:: img/correlation/correlation6.png
   :width: 70%
   :align: center


Multivariate Correlation
------------------------

We can also run a correlation between many variables in a single model. The easiest way to do this with ProbFlow is to use a ``CorrelationMatrixParameter`` to model the entire correlation matrix :math:`\mathbf{R}`. Then, assuming our data is normalized to have 0 mean and unit standard deviation,

.. math::

    \mathbf{X} \sim \text{MultivariateNormal}(\boldsymbol{\mu}=\mathbf{0}, ~ \mathbf{\Sigma}=\mathbf{R})

Let's generate some multivariate data with varying degrees of correlation between the parameters.

.. code-block:: python3

    D = 4
    N = 500
    mu_true = np.zeros(D)

    L = np.zeros((D, D))
    L[np.tril_indices(D, k=-1)] = randn(D * (D - 1) // 2)
    L += np.eye(D)
    L /= np.linalg.norm(L, axis=-1, keepdims=True)
    cov_true = L @ L.T

    y = rng.multivariate_normal(mu_true, cov_true, size=N).astype("float32")
    y /= np.std(y, axis=0, keepdims=True)

.. code-block:: pycon

    >> cov_true
    array([[ 1.        , -0.79967981, -0.08700692,  0.23753159],
       [-0.79967981,  1.        ,  0.5611714 , -0.41364839],
       [-0.08700692,  0.5611714 ,  1.        ,  0.09148047],
       [ 0.23753159, -0.41364839,  0.09148047,  1.        ]])

.. code-block:: python3

    fig, ax = plt.subplots(D, D, figsize=(9, 9))
    for d1 in range(D):
        for d2 in range(D):
            ax[d1, d2].plot(y[:, d1], y[:, d2], '.')
            ax[d1, d2].set_xlabel(d1)
            ax[d1, d2].set_ylabel(d2)
    plt.tight_layout()
    plt.show()

.. image:: img/correlation/correlation7.png
   :width: 99%
   :align: center


Then we can define the ProbFlow model. Here we just use the ``CorrelationMatrixParameter`` to model the covariance matrix of the data (since we're assuming it's normalized):

.. code-block:: python3

    class BayesianCorrelationMultivariate(pf.Model):
        def __init__(self, d: int):
            self.mu = tf.zeros([d])
            self.R = pf.CorrelationMatrixParameter(d=d)

        def __call__(self):
            return pf.MultivariateNormal(self.mu, self.R())

.. code-block:: python3

    model = BayesianCorrelationMultivariate(d=y.shape[1])
    model.fit(y, batch_size=250, epochs=400)


The fit posteriors line up with the true correlation values we used to generate the data:

.. code-block:: python3

    R_samples = model.R.posterior_sample(n=1000)

    fig, ax = plt.subplots(D, D, figsize=(10, 8))
    for d1 in range(D):
        for d2 in range(D):
            plt.subplot(D, D, d1*D + d2 + 1)
            if d1 != d2:
                pf.utils.plotting.plot_dist(R_samples[:, d1, d2], xlabel=f"{d1} x {d2} correlation", ci=0.8)
                plt.xlim(-1, 1)
                plt.axvline(cov_true[d1, d2], linestyle="--", color=sns.color_palette()[0])
            else:
                plt.gca().axis('off')
    plt.tight_layout()
    plt.show()

.. image:: img/correlation/correlation8.png
   :width: 99%
   :align: center


And the posterior predictive distribution (orange) matches the data (blue) nicely:

.. code-block:: python3

    pp_samples = model.predictive_sample(n=1000)

    fig, ax = plt.subplots(D, D, figsize=(9, 9))
    for d1 in range(D):
        for d2 in range(D):
            if d1 != d2:
                ax[d1, d2].plot(y[:, d1], y[:, d2], '.')
                sns.kdeplot(x=pp_samples[:, d1], y=pp_samples[:, d2], ax=ax[d1, d2])
                ax[d1, d2].set_xlabel(d1)
                ax[d1, d2].set_ylabel(d2)
            else:
                ax[d1, d2].axis('off')
    plt.tight_layout()
    plt.show()

.. image:: img/correlation/correlation9.png
   :width: 99%
   :align: center
