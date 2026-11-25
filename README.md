# Ball catching with dynamic movement primitives

Fit a six-joint movement primitive to demonstrations and use the fitted policy to catch a ball with a simulated robot arm. The clone includes the MuJoCo robot assets, demonstrations, fitted primitive and a recorded rollout in `results/ballcatch.mp4`.

## Run

Use Ubuntu 22.04 or WSL2 with Python 3.10 and uv. Install the system OpenGL libraries (Mesa OSMesa for CPU rendering or EGL for supported GPUs). Use a desktop display for interactive playback. Run from the repository root.

```sh
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
python main.py recons
python main.py
```

The first command after activation fits one demonstration and plots each joint. The second evaluates the saved primitive for 20 episodes and writes the rollout video. For a headless evaluation use:

```sh
python -c "from main import *; env = make_env(n_substeps=1); test_policy(env, BallCatchDMPPolicy(DMP.load(TRAINED_DMP_PATH), dt=env.dt), eval_episodes=1, render_freq=0); env.close()"
```

Run `python main.py tuning` to fit and select a primitive using demonstration reconstruction error. This replaces `results/trained_dmp.pkl`.

## Credits

The CSC2626 materials provide the ball-catching task, demonstrations and simulation infrastructure. Project code fits and evaluates the movement primitives and adapts the environment to the official MuJoCo Python bindings. The DMP implementation cites Pastor et al. (ICRA 2009).
