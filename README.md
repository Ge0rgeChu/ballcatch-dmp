# Catching a ball with dynamic movement primitives

![The simulated UR10 arm swings its cup up to catch the ball](results/ballcatch.gif)

*One of the six successful catches from the evaluation, slowed to 0.4× speed.*

A UR10 arm holding a cup has to catch a thrown ball in a MuJoCo simulation. Rather than learning a policy from scratch, the catching motion is stored as a dynamic movement primitive (DMP) fitted to demonstrated joint trajectories. For each throw, an optimizer in the environment finds the joint configuration where the cup meets the ball, and the primitive generates a smooth motion from the arm's start pose to that goal. A grid search picked 25 basis functions and a stiffness of 15 by how well the primitive reproduces the demonstrations. The fitted primitive caught the ball in 6 of 20 evaluation episodes (30%). A recording of the evaluation is in [`results/ballcatch.mp4`](results/ballcatch.mp4).

## How it works

A DMP describes each joint as a damped spring pulled toward a goal angle, plus a learned forcing term that shapes the path along the way.

- **Spring and damper.** On its own, the spring moves each joint smoothly to the goal and stops there. Damping is set to critical so it does not overshoot.
- **Forcing term.** A weighted sum of Gaussian basis functions adds the shape of the demonstrated motion. It is driven by a phase variable that decays from 1 toward 0, so its effect fades out and the joint always settles at the goal.
- **Fitting.** The demonstrations are resampled to a common length. Their velocities and accelerations give the forcing term each one needs, and the basis weights come from one least-squares solve (`dmp.py`, following Pastor et al., ICRA 2009).
- **Generalizing.** Because the start, the goal and the duration are inputs, the same primitive can be aimed at a new catching pose for every throw. At each control step the policy (`policy.py`) asks the primitive for the next joint velocity and sends the difference from the current velocity as the action.
- **Choosing hyperparameters.** `python main.py tuning` tries every combination of basis-function count (10 to 70) and stiffness (2.5 to 40) and keeps the one with the lowest reconstruction error on the demonstrations.

The plots below compare one demonstration (GT) with the primitive's rollout for the first two joints. All six are in `results/recons_*.png`.

<p>
  <img src="results/recons_1.png" width="49%" alt="Joint 1: demonstration and DMP rollout">
  <img src="results/recons_2.png" width="49%" alt="Joint 2: demonstration and DMP rollout">
</p>

## Results

From `results/report.txt`, evaluating the saved primitive (`results/trained_dmp.pkl`):

| Episodes | Catches | Success rate | Average reward |
|---|---|---|---|
| 20 | 6 | 30% | -21.89 |

## Setup

Tested on Ubuntu 22.04 and WSL2 with Python 3.10. Install the system OpenGL libraries (Mesa OSMesa for CPU rendering, or EGL on supported GPUs) and [uv](https://docs.astral.sh/uv/), then from the repository root:

```sh
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

## Run

```sh
python main.py recons   # fit one demonstration and plot each joint
python main.py          # evaluate the saved primitive for 20 episodes and record the video
```

Interactive playback needs a desktop display. For a headless one-episode evaluation:

```sh
python -c "from main import *; env = make_env(n_substeps=1); test_policy(env, BallCatchDMPPolicy(DMP.load(TRAINED_DMP_PATH), dt=env.dt), eval_episodes=1, render_freq=0); env.close()"
```

`python main.py tuning` reruns the hyperparameter search and replaces `results/trained_dmp.pkl`.

## Credits

Built on materials from the University of Toronto course CSC2626, which provide the ball-catching task, the demonstrations and the simulation code in `ballcatch_env/`. The coursework implements the DMP fitting and rollout, the catching policy and the hyperparameter search, and adapts the environment to the official MuJoCo Python bindings. The DMP formulation follows P. Pastor, H. Hoffmann, T. Asfour and S. Schaal, "Learning and generalization of motor skills by learning from demonstration," ICRA 2009.
