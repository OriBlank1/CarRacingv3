# Learning to Drive from Pixels: DQN vs. Double DQN

Two deep reinforcement learning agents that learn to drive in Gymnasium's `CarRacing-v3` using only images of the track. I trained a Deep Q-Network (DQN) and a Double DQN with the same network and settings, then compared them on 20 tracks neither had seen.

**Result:** Double DQN averaged a 41% higher return than DQN (587.90 vs. 415.79).

<!-- After converting video2.mp4 (the Double DQN clip) to H.264, remove the comment markers around this line:
[Watch the Double DQN agent drive](double_dqn.mp4)
-->

## Results

Each agent drove one episode on each of the same 20 held-out tracks, with no random exploration.

| Metric | DQN | Double DQN |
|---|---:|---:|
| Mean episode return | 415.79 | **587.90** |
| Standard deviation across tracks | 187.07 | 236.40 |
| Mean maximum Q-value | 10.31 | 29.36 |
| Selected checkpoint (decisions) | 30,000 | 45,000 |
| Total run time, including evaluation (minutes) | **61.67** | 191.76 |

Double DQN did better on average but was less consistent from track to track. Both agents could follow the road, but sometimes swerved onto the grass and took a while to recover.

### Learning curves

![Two line charts comparing DQN and Double DQN during training: mean validation return on the left, mean maximum predicted Q-value on the right](learning_curves.png)

DQN's validation return peaked at 30,000 decisions and Double DQN's at 45,000, so those checkpoints were used for the final test. Progress was uneven for both, and by 50,000 decisions their validation returns were nearly the same.

## How it works

**Input.** Each frame is converted to an 84 × 84 grayscale image. The last four are stacked so the network can see motion, which a single image can't show.

**Actions.** A custom wrapper maps seven discrete actions to steering, gas, and brake values: coast, gentle left with gas, gentle right with gas, sharp left, sharp right, straight with gas, and brake. Each action repeats for up to four environment steps.

**Network.** Three convolutional layers feed a 512-unit fully connected layer, which outputs one Q-value per action.

| Layer | Filters | Kernel | Stride |
|---|---:|---:|---:|
| Conv 1 | 32 | 8 × 8 | 4 |
| Conv 2 | 64 | 4 × 4 | 2 |
| Conv 3 | 64 | 3 × 3 | 1 |

**DQN vs. Double DQN.** The two agents differ only in how they estimate the value of the next state:

- **DQN** uses the target network to both choose and score the next action.
- **Double DQN** uses the online network to choose the action and the target network to score it. This is meant to reduce DQN's tendency to overestimate action values.

## Training setup

| Setting | Value |
|---|---|
| Training budget | 50,000 decisions per agent |
| Optimizer | Adam, learning rate 0.0001 |
| Discount factor | 0.99 |
| Replay buffer | 20,000 transitions |
| Batch size | 64 |
| Warmup | 1,500 decisions |
| Training frequency | Every 4 decisions |
| Target network update | Every 2,000 decisions |
| Exploration | Epsilon-greedy, 1.0 to 0.05 over the first 60% of training |
| Loss | Huber (Smooth L1) |
| Gradient clipping | Maximum norm of 10 |
| Training reward clipping | -10 to 5 |

Training, validation, and test tracks were kept separate. The checkpoint with the best mean return on 10 validation tracks was used for the final test.

| Split | Track seeds |
|---|---|
| Validation | 20000–20009 |
| Test | 30000–30019 |

## Limitations

- **One training run per agent.** Both used seed 1337. Repeating the comparison with more seeds would show how much of the gap is due to chance.
- **Results depend on the checkpoint.** The test compares each agent's best validation checkpoint, not its final one.
- **Custom setup.** The seven-action wrapper, the reward clipping, and skipping the opening camera zoom mean these scores aren't directly comparable with results from the standard environment.
- **Run time isn't a fair speed comparison.** It is elapsed clock time from one run each and includes validation and testing. Double DQN adds only a small amount of computation per update, so the algorithm alone is unlikely to explain the gap.
- **Small training budget.** 50,000 decisions is short for this kind of task.

**Next step:** repeat both agents over several seeds, using the environment's five built-in discrete actions and unmodified rewards.

## Built with

Python 3.11.4, Gymnasium 1.2.1, and PyTorch 2.15.0. Trained on Windows 11 with an NVIDIA GeForce RTX 3070 Laptop GPU.

## Running it

Install the dependencies:

```
pip install -r requirements.txt
```

Train each agent. This also runs the final test:

```
python train_dqn.py --mode train --seed 1337 --decisions 50000
python train_ddqn.py --mode train --seed 1337 --decisions 50000
```

Scores and the best checkpoints are saved in `results/`. To record a checkpoint driving one of the test tracks:

```
python train_dqn.py --mode video --ckpt results/dqn_seed1337_best.pt --track_seed 30000
python train_ddqn.py --mode video --ckpt results/ddqn_seed1337_best.pt --track_seed 30000
```

A GPU is used if PyTorch can find one.

## About

This was my final project for CAP 4613, Deep and Reinforcement Learning Fundamentals, at Florida State University in Fall 2026. I used AI assistance while developing it.

Ori Blank | [GitHub](https://github.com/OriBlank1) | [LinkedIn](https://www.linkedin.com/in/blankori11/)
