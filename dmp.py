import numpy as np
import scipy.interpolate
import pickle


class DMP(object):
    """
        Dynamic Movement Primitives wlearned by Locally Weighted Regression (LWR).

    Implementation of P. Pastor, H. Hoffmann, T. Asfour and S. Schaal, "Learning and generalization of
    motor skills by learning from demonstration," 2009 IEEE International Conference on Robotics and
    Automation, 2009, pp. 763-768, doi: 10.1109/ROBOT.2009.5152385.
    """

    def __init__(self, nbasis=30, K_vec=10 * np.ones((6,)), weights=None):
        self.nbasis = nbasis  # Basis function number
        self.K_vec = K_vec

        self.K = np.diag(self.K_vec)  # Spring constant
        self.D = np.diag(2 * np.sqrt(self.K_vec))  # Damping constant, critically damped

        # used to determine the cutoff for s
        self.convergence_rate = 0.01
        self.alpha = -np.log(self.convergence_rate)

        # Creating basis functions and psi_matrix
        # Centers logarithmically distributed between 0.001 and 1
        self.basis_centers = np.logspace(-3, 0, num=self.nbasis)
        self.basis_variances = self.nbasis / (self.basis_centers**2)

        self.weights = weights

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(
                dict(
                    nbasis=self.nbasis,
                    K_vec=self.K_vec,
                    weights=self.weights,
                ),
                f,
            )

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        dmp = cls(nbasis=data["nbasis"], K_vec=data["K_vec"], weights=data["weights"])
        return dmp

    @staticmethod
    def _gradient_nd(x, t):
        g1 = (x[:, 1:, :] - x[:, :-1, :]) / (t[:, 1:, None] - t[:, :-1, None])
        g = np.zeros_like(x)
        g[:, 0, :] = g1[:, 0, :]
        g[:, -1, :] = g1[:, -1, :]
        g[:, 1:-1, :] = (g1[:, 1:, :] + g1[:, :-1, :]) / 2
        return g

    def learn(self, X, T):
        """
        Learn the weights of the DMP using Locally Weighted Regression.

        X: demonstrated trajectories. Has shape [number of demos, number of timesteps,  dofs].
        T: corresponding timings. Has shape [number of demos, number of timesteps].
            It is assumed that trajectories start at t=0
        """
        #
        num_demos = X.shape[0]
        num_timesteps = X.shape[1]

        # Initial position : [num_demos, num_timesteps, num_dofs]
        x0 = np.tile(X[:, 0, :][:, None, :], (1, num_timesteps, 1))
        # Goal position : [num_demos, num_timesteps, num_dofs]
        g = np.tile(X[:, -1, :][:, None, :], (1, num_timesteps, 1))
        # Duration of the demonstrations
        tau = T[:, -1]

        # Compute s(t) for each step in the demonstrations
        # Pastor et al. (2009), Eq(4): s(0)=1 gives s(t)=exp(-alpha*t/tau)
        s = np.exp(-self.alpha * T / tau[:, None])

        # Compute x_dot and x_ddot using numerical differentiation (np.graident)
        x_dot = np.stack([np.gradient(X[i], T[i], axis=0) for i in range(num_demos)])

        x_ddot = np.stack([np.gradient(x_dot[i], T[i], axis=0) for i in range(num_demos)])

        # Temporal Scaling by tau.
        # Pastor et al. (2009), Eq(7): v = tau * x_dot
        # v_dot = tau * x_ddot
        v_dot = tau[:, None, None] * x_ddot
        v = tau[:, None, None] * x_dot

        #Compute f_target(s) based on Equation 8.
        damping = np.diag(self.D)
        f_s_target = (tau[:, None, None] * v_dot + v * damping) / self.K_vec - (g - X) + (g - x0) * s[:, :, None]


        # Compute psi(s). Hint: shape should be [num_demos, num_timesteps, nbasis]
        # Pastor et al. (2009), Gaussian basis functions below Eq(3)
        psi = np.exp(-self.basis_variances * (s[:, :, None] - self.basis_centers) ** 2)

        # Solve a least squares problem for the weights.
        # Hint: minimize f_target(s) - f_w(s) wrt to w
        # Hint: you can use np.linalg.lstsq
        # Pastor et al. (2009), Eq. (3): f(s) = sum_i w_i * psi_i(s) * s / sum_i psi_i(s).
        features = psi / psi.sum(axis=2, keepdims=True) * s[:, :, None]

        self.weights = np.linalg.lstsq(features.reshape(-1, self.nbasis), f_s_target.reshape(-1, X.shape[2]), rcond=None)[0]

    def execute(self, t, dt, tau, x0, g, x_t, xdot_t):
        """
        Query the DMP at time t, with current position x_t, and velocity xdot_t.
        The parameter tau controls temporal scaling, x0 sets the initial position
        and g sets the goal for the trajectory.

        Returns the next position x_{t + dt} and velocity x_{t + dt}
        """
        if self.weights is None:
            raise ValueError("Cannot execute DMP before parameters are set by DMP.learn()")

        # Calculate s(t) by integrating
        s = np.exp(((-self.alpha / tau) * t))

        # Compute f(s). See equation 3.
        psi = np.exp(-self.basis_variances * (s - self.basis_centers) ** 2)
        features = psi / psi.sum() * s
        f_s = features @ self.weights

        # Temporal Scaling
        v_t = tau * xdot_t

        # Calculate acceleration. Equation 6
        damping = np.diag(self.D)
        v_dot_t = (self.K_vec * (g - x_t) - damping * v_t - self.K_vec * (g - x0) * s + self.K_vec * f_s) / tau

        # Calculate next position and velocity
        # Eq. (7): x_ddot = v_dot / tau
        x_ddot = v_dot_t / tau
        xdot_tp1 = xdot_t + x_ddot * dt
        x_tp1 = x_t + xdot_tp1 * dt

        return x_tp1, xdot_tp1

    def rollout(self, dt, tau, x0, g):
        time = 0
        x = x0
        x_dot = np.zeros_like(x0)
        X = [x0]

        while time <= tau:
            x, x_dot = self.execute(t=time, dt=dt, tau=tau, x0=x0, g=g, x_t=x, xdot_t=x_dot)
            time += dt
            X.append(x)

        return np.stack(X)

    @staticmethod
    def interpolate(trajectories, initial_dt):
        """
        Combine the given variable length trajectories into a fixed length array
        by interpolating shorter arrays to the maximum given sequence length.

        trajectories: A list of N arrays of shape (T_i, num_dofs) where T_i is the number
            of time steps in trajectory i
        initial_dt: A scalar corresponding to the duration of each time step.
        """
        length = max(len(traj) for traj in trajectories)
        dofs = trajectories[0].shape[1]

        X = np.zeros((len(trajectories), length, dofs))
        T = np.zeros((len(trajectories), length))

        for i, traj in enumerate(trajectories):
            old_time = np.arange(len(traj)) * initial_dt
            T[i] = np.linspace(0, old_time[-1], length)

            interp = scipy.interpolate.interp1d(old_time, traj, kind="linear", axis=0)

            X[i] = interp(T[i])

        return X, T
