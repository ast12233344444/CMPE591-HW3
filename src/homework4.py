import torch
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from torch import optim
from tqdm import tqdm

import environment


class CNP(torch.nn.Module):
    def __init__(self, in_shape, hidden_size, num_hidden_layers, min_std=0.1):
        super(CNP, self).__init__()
        self.d_x = in_shape[0]
        self.d_y = in_shape[1]

        self.encoder = []
        self.encoder.append(torch.nn.Linear(self.d_x + self.d_y, hidden_size))
        self.encoder.append(torch.nn.ReLU())
        for _ in range(num_hidden_layers - 1):
            self.encoder.append(torch.nn.Linear(hidden_size, hidden_size))
            self.encoder.append(torch.nn.ReLU())
        self.encoder.append(torch.nn.Linear(hidden_size, hidden_size))
        self.encoder = torch.nn.Sequential(*self.encoder)

        self.query = []
        self.query.append(torch.nn.Linear(hidden_size + self.d_x, hidden_size))
        self.query.append(torch.nn.ReLU())
        for _ in range(num_hidden_layers - 1):
            self.query.append(torch.nn.Linear(hidden_size, hidden_size))
            self.query.append(torch.nn.ReLU())
        self.query.append(torch.nn.Linear(hidden_size, 2 * self.d_y))
        self.query = torch.nn.Sequential(*self.query)

        self.min_std = min_std

    def nll_loss(self, observation, target, target_truth, observation_mask=None, target_mask=None):
        '''
        The original negative log-likelihood loss for training CNP.
        Parameters
        ----------
        observation : torch.Tensor
            (n_batch, n_context, d_x+d_y) sized tensor that contains context
            points.
            d_x: the number of query dimensions
            d_y: the number of target dimensions.
        target : torch.Tensor
            (n_batch, n_target, d_x) sized tensor that contains query dimensions
            of target (query) points.
            d_x: the number of query dimensions.
            note: n_context and n_target does not need to be the same size.
        target_truth : torch.Tensor
            (n_batch, n_target, d_y) sized tensor that contains target
            dimensions (i.e., prediction dimensions) of target points.
            d_y: the number of target dimensions
        observation_mask : torch.Tensor
            (n_batch, n_context) sized tensor indicating which entries should be
            used in aggregation. Used for batch input.
        target_mask : torch.Tensor
            (n_batch, n_target) sized tensor indicating which entries should be
            used for loss calculation. Used for batch input.
        Returns
        -------
        loss : torch.Tensor (float)
            The NLL loss.
        '''
        mean, std = self.forward(observation, target, observation_mask)
        dist = torch.distributions.Normal(mean, std)
        nll = -dist.log_prob(target_truth)
        if target_mask is not None:
            # sum over the sequence (i.e. targets in the sequence)
            nll_masked = (nll * target_mask.unsqueeze(2)).sum(dim=1)
            # compute the number of entries for each batch entry
            nll_norm = target_mask.sum(dim=1).unsqueeze(1)
            # first normalize, then take an average over the batch and dimensions
            loss = (nll_masked / nll_norm).mean()
        else:
            loss = nll.mean()
        return loss

    def forward(self, observation, target, observation_mask=None):
        '''
        Forward pass of CNP.
        Parameters
        ----------
        observation : torch.Tensor
            (n_batch, n_context, d_x+d_y) sized tensor where d_x is the number
            of the query dimensions, d_y is the number of target dimensions.
        target : torch.Tensor
            (n_batch, n_target, d_x) sized tensor where d_x is the number of
            query dimensions. n_context and n_target does not need to be the
            same size.
        observation_mask : torch.Tensor
            (n_batch, n_context) sized tensor indicating which entries should be
            used in aggregation.
        Returns
        -------
        mean : torch.Tensor
            (n_batch, n_target, d_y) sized tensor containing the mean
            prediction.
        std : torch.Tensor
            (n_batch, n_target, d_y) sized tensor containing the standard
            deviation prediction.
        '''
        h = self.encode(observation)
        r = self.aggregate(h, observation_mask=observation_mask)
        h_cat = self.concatenate(r, target)
        query_out = self.decode(h_cat)
        mean = query_out[..., :self.d_y]
        logstd = query_out[..., self.d_y:]
        std = torch.nn.functional.softplus(logstd) + self.min_std
        return mean, std

    def encode(self, observation):
        h = self.encoder(observation)
        return h

    def decode(self, h):
        o = self.query(h)
        return o

    def aggregate(self, h, observation_mask):
        # this operation is equivalent to taking mean but for
        # batched input with arbitrary lengths at each entry
        # the output should have (batch_size, dim) shape

        if observation_mask is not None:
            h = (h * observation_mask.unsqueeze(2)).sum(dim=1)  # mask unrelated entries and sum
            normalizer = observation_mask.sum(dim=1).unsqueeze(1)  # compute the number of entries for each batch entry
            r = h / normalizer  # normalize
        else:
            # if observation mask is none, we assume that all entries
            # in the batch has the same length
            r = h.mean(dim=1)
        return r

    def concatenate(self, r, target):
        num_target_points = target.shape[1]
        r = r.unsqueeze(1).repeat(1, num_target_points, 1)  # repeating the same r_avg for each target
        h_cat = torch.cat([r, target], dim=-1)
        return h_cat


class Hw5Env(environment.BaseEnv):
    def __init__(self, render_mode="gui") -> None:
        self._render_mode = render_mode
        self.viewer = None
        self._init_position = [0.0, -np.pi/2, np.pi/2, -2.07, 0, 0, 0]
        self._joint_names = [
            "ur5e/shoulder_pan_joint",
            "ur5e/shoulder_lift_joint",
            "ur5e/elbow_joint",
            "ur5e/wrist_1_joint",
            "ur5e/wrist_2_joint",
            "ur5e/wrist_3_joint",
            "ur5e/robotiq_2f85/right_driver_joint"
        ]
        self.reset()
        self._joint_qpos_idxs = [self.model.joint(x).qposadr for x in self._joint_names]
        self._ee_site = "ur5e/robotiq_2f85/gripper_site"

    def _create_scene(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        scene = environment.create_tabletop_scene()
        obj_pos = [0.5, 0.0, 1.5]
        height = np.random.uniform(0.03, 0.1)
        self.obj_height = height
        environment.create_object(scene, "box", pos=obj_pos, quat=[0, 0, 0, 1],
                                  size=[0.03, 0.03, height], rgba=[0.8, 0.2, 0.2, 1],
                                  name="obj1")
        return scene

    def state(self):
        if self._render_mode == "offscreen":
            self.viewer.update_scene(self.data, camera="frontface")
            pixels = torch.tensor(self.viewer.render().copy(), dtype=torch.uint8).permute(2, 0, 1)
        else:
            pixels = self.viewer.read_pixels(camid=0).copy()
            pixels = torch.tensor(pixels, dtype=torch.uint8).permute(2, 0, 1)
            pixels = transforms.functional.center_crop(pixels, min(pixels.shape[1:]))
            pixels = transforms.functional.resize(pixels, (128, 128))
        return pixels / 255.0

    def high_level_state(self):
        ee_pos = self.data.site(self._ee_site).xpos[1:]
        obj_pos = self.data.body("obj1").xpos[1:]
        return np.concatenate([ee_pos, obj_pos, [self.obj_height]])


def bezier(p, steps=100):
    t = np.linspace(0, 1, steps).reshape(-1, 1)
    curve = np.power(1-t, 3)*p[0] + 3*np.power(1-t, 2)*t*p[1] + 3*(1-t)*np.power(t, 2)*p[2] + np.power(t, 3)*p[3]
    return curve, t

def train_model(model, optimizer, X_tensor, Y_tensor, epochs, batch_size):
    num_trajectories = X_tensor.shape[0]
    model.train()
    train_losses = []
    for epoch in range(epochs):
        permutation = torch.randperm(num_trajectories)
        epoch_loss = 0.0

        for i in range(0, num_trajectories, batch_size):
            indices = permutation[i: i + batch_size]
            batch_X = X_tensor[indices]
            batch_Y = Y_tensor[indices]

            perm = torch.randperm(seq_len)
            num_context = np.random.randint(1, seq_len // 2)
            context_idxs = perm[:num_context]
            ooc_idxs = perm[num_context:]

            obs_X = batch_X[:, context_idxs, :]
            obs_Y = batch_Y[:, context_idxs, :]
            observation = torch.cat([obs_X, obs_Y], dim=-1)  # Shape: (Batch, num_context, 6)

            target = batch_X[:, ooc_idxs, :]
            target_truth = batch_Y[:, ooc_idxs, :]

            optimizer.zero_grad()
            loss = model.nll_loss(observation, target, target_truth)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        # Calculate average loss for the epoch and store it
        avg_loss = epoch_loss / (num_trajectories / batch_size)
        train_losses.append(avg_loss)

        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}] | NLL Loss: {avg_loss:.4f}")

    return model, train_losses


if __name__ == "__main__":
    env = Hw5Env(render_mode='offscreen')
    states_arr = []
    time_arr = []
    cond_arr = []
    n_trials = 200

    for i in tqdm(range(n_trials)):
        env.reset()
        p_1 = np.array([0.5, 0.3, 1.04])
        p_2 = np.array([0.5, 0.15, np.random.uniform(1.04, 1.4)])
        p_3 = np.array([0.5, -0.15, np.random.uniform(1.04, 1.4)])
        p_4 = np.array([0.5, -0.3, 1.04])
        points = np.stack([p_1, p_2, p_3, p_4], axis=0)
        curve, times = bezier(points)
        env._set_ee_in_cartesian(curve[0], rotation=[-90, 0, 180], n_splits=100, max_iters=100, threshold=0.05)
        states = []
        for p in curve:
            env._set_ee_pose(p, rotation=[-90, 0, 180], max_iters=10)
            states.append(env.high_level_state())
        states = np.stack(states)
        time_arr.append(times)
        cond_arr.append(states[:, -1])
        states_arr.append(states)
        print(f"Collected {i+1} trajectories.", end="\r")

    cond_arr = np.array(cond_arr)
    time_arr = np.array(time_arr)

    seq_len = 100
    d_x = 2
    d_y = 4

    X_data = np.zeros((n_trials, seq_len, d_x))
    Y_data = np.zeros((n_trials, seq_len, d_y))

    for i, states in enumerate(states_arr):
        t = time_arr[i]
        h = states[:, 4].reshape(seq_len, 1)

        X_data[i] = np.concatenate([t, h], axis=1)
        Y_data[i] = states[:, :4]

    X_tensor = torch.tensor(X_data, dtype=torch.float32)
    Y_tensor = torch.tensor(Y_data, dtype=torch.float32)

    model = CNP(in_shape=(d_x, d_y), hidden_size=128, num_hidden_layers=3)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    epochs = 150
    batch_size = 10

    model, train_losses = train_model(model, optimizer, X_tensor, Y_tensor, epochs, batch_size)

    # ---------------------------------------------------------
    # STEP 3: TESTING & EVALUATION (100 New Random Tests)
    # ---------------------------------------------------------
    print("\nStarting evaluation on 100 new tests...")
    model.eval()

    n_tests = 100  # Set to 100 to meet homework requirements

    # Track overall MSEs
    ee_mses, obj_mses = [], []

    # Track individual axis MSEs
    e_y_mses, e_z_mses, o_y_mses, o_z_mses = [], [], [], []

    for _ in tqdm(range(n_tests)):
        # 1. Generate a new random trajectory for testing
        env.reset()
        p_1 = np.array([0.5, 0.3, 1.04])
        p_2 = np.array([0.5, 0.15, np.random.uniform(1.04, 1.4)])
        p_3 = np.array([0.5, -0.15, np.random.uniform(1.04, 1.4)])
        p_4 = np.array([0.5, -0.3, 1.04])
        points = np.stack([p_1, p_2, p_3, p_4], axis=0)
        curve, times = bezier(points)

        env._set_ee_in_cartesian(curve[0], rotation=[-90, 0, 180], n_splits=100, max_iters=100, threshold=0.05)
        states = []
        for p in curve:
            env._set_ee_pose(p, rotation=[-90, 0, 180], max_iters=10)
            states.append(env.high_level_state())

        states = np.stack(states)

        # 2. Format the single trajectory into tensors
        t = times
        h = states[:, 4].reshape(seq_len, 1)

        test_X = torch.tensor(np.concatenate([t, h], axis=1), dtype=torch.float32).unsqueeze(0)
        test_Y = torch.tensor(states[:, :4], dtype=torch.float32).unsqueeze(0)

        # 3. Randomly sample context (observations) and target queries
        n_context = np.random.randint(1, seq_len // 2)
        n_target = np.random.randint(1, seq_len)

        context_idxs = torch.randperm(seq_len)[:n_context]
        target_idxs = torch.randperm(seq_len)[:n_target]

        obs_X = test_X[:, context_idxs, :]
        obs_Y = test_Y[:, context_idxs, :]
        observation = torch.cat([obs_X, obs_Y], dim=-1)

        target = test_X[:, target_idxs, :]
        target_truth = test_Y[:, target_idxs, :]

        # 4. Predict using the trained CNP
        with torch.no_grad():
            pred_mean, pred_std = model(observation, target)

        # 5. Calculate MSE for this test
        sq_error = (pred_mean - target_truth) ** 2

        # Overall End-Effector and Object MSEs
        ee_mse = sq_error[0, :, :2].mean().item()
        obj_mse = sq_error[0, :, 2:4].mean().item()

        # Individual axis MSEs (Indices: 0=e_y, 1=e_z, 2=o_y, 3=o_z)
        e_y_mse = sq_error[0, :, 0].mean().item()
        e_z_mse = sq_error[0, :, 1].mean().item()
        o_y_mse = sq_error[0, :, 2].mean().item()
        o_z_mse = sq_error[0, :, 3].mean().item()

        ee_mses.append(ee_mse)
        obj_mses.append(obj_mse)
        e_y_mses.append(e_y_mse)
        e_z_mses.append(e_z_mse)
        o_y_mses.append(o_y_mse)
        o_z_mses.append(o_z_mse)

    # ---------------------------------------------------------
    # STEP 4: VISUALIZATION
    # ---------------------------------------------------------

    # 1. Plot the Training Loss Curve
    fig_loss, ax_loss = plt.subplots(figsize=(8, 5))
    ax_loss.plot(range(1, epochs + 1), train_losses, color='#2C3E50', linewidth=2)
    ax_loss.set_title('Training Loss Curve')
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Negative Log-Likelihood (NLL) Loss')
    ax_loss.grid(axis='both', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("training_loss.png")
    plt.show()

    # Calculate means and stds for overall errors
    ee_mean, ee_std = np.mean(ee_mses), np.std(ee_mses)
    obj_mean, obj_std = np.mean(obj_mses), np.std(obj_mses)

    print(f"\nFinal Results over {n_tests} tests:")
    print(f"End-Effector (All): {ee_mean:.4f} ± {ee_std:.4f}")
    print(f"Object (All):       {obj_mean:.4f} ± {obj_std:.4f}")

    # 2. Create the Bar Plot
    labels = ['EE (All)', 'Obj (All)']
    means = [ee_mean, obj_mean]
    stds = [ee_std, obj_std]

    # Assign distinct colors to the 6 bars
    colors = ['#4C72B0', '#C44E52']

    fig_bar, ax_bar = plt.subplots(figsize=(10, 6))

    bars = ax_bar.bar(labels, means, yerr=stds, capsize=10, color=colors, alpha=0.8, edgecolor='black')

    ax_bar.set_ylabel('Mean Squared Error (MSE)')
    ax_bar.set_title('CNP Prediction Error by Axis')
    ax_bar.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig("error_plot.png")
    plt.show()

    # 3. Existing Trajectory Plot
    fig_traj, ax_traj = plt.subplots(1, 2, figsize=(10, 5))
    for states in states_arr:
        ax_traj[0].plot(states[:, 0], states[:, 1], alpha=0.2, color="b")
        ax_traj[0].set_xlabel("e_y")
        ax_traj[0].set_ylabel("e_z")
        ax_traj[1].plot(states[:, 2], states[:, 3], alpha=0.2, color="r")
        ax_traj[1].set_xlabel("o_y")
        ax_traj[1].set_ylabel("o_z")
    plt.tight_layout()
    plt.show()