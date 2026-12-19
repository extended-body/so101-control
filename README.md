# so101-control

Move an SO-101 follower arm with your hand and voice, with the keyboard, or from another program.

| Script | What moves the arm |
| --- | --- |
| `hand_ee_control.py` | Your hand in front of the webcam, plus two spoken words |
| `keyboard_ee_control.py` | Keys that move the gripper through space |
| `keyboard_joint_control.py` | Keys that move one joint at a time |
| `external-controller.py` | Commands another program sends over a local socket |

Built on [LeRobot](https://github.com/huggingface/lerobot). Hand detection and speech recognition run on your machine.

## Setup

You need Python 3.12, macOS or Linux, and an SO-101 follower arm
[assembled and with its motors set up](https://huggingface.co/docs/lerobot/so101).

```bash
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env`:

- `PORT`: the serial port of the arm. `lerobot-find-port` finds it.
- `ROBOT_ID`: the LeRobot id of the arm, which names its calibration file. An arm without one is calibrated the first
  time you connect; just follow the prompts.

Run the scripts from this folder: they look for `.env` and the robot description (`SO101/`) there.

## Safety

- Keep the power switch within reach. Neither the voice commands nor the keys are an emergency stop.
- **The motors let go when a script ends, and a raised arm drops.** Lower it first, or say "stop" in the hand script.
- The arm knows nothing about what stands around it. Only the hand script keeps the gripper above the table.
- "link" and "stop" move the whole arm: keep the space in front of and above it clear. Words that sound like "stop" may
  fold it too.

## Hand and voice

```bash
brew install llama.cpp
python3 hand_ee_control.py
```

The first run downloads about 3.6 GB of models. On macOS, allow your terminal app to use the camera and the microphone.

1. Say **"link"**, on its own. The arm rises to middle height with the gripper pointing down, then follows your hand.
2. Move your hand: the gripper goes where your palm is. An open hand opens it halfway, a fist closes it.
3. Say **"stop"**. The arm lets go of your hand and folds. This works within a sentence too.

A high beep confirms "link", a low one "stop". With no hand in sight, the arm rests.

### The window

The image is a window onto a vertical plane in front of the arm, so the gripper draws the same shapes as your hand.
The dot is your palm. The ring is the gripper, as wide as the gripper is open. The thin outline is as far as the gripper
can go; beyond it, it stays at the nearest point.

The bottom line says what the arm is doing: `STANDBY`, `RAISING`, `LINKED` (following your hand) or `FOLDING`.

With the window in focus, `h` freezes the arm whatever it is doing (say "link" to go on), and `q` or Esc quits.

The raised and folded poses are in `ee_control/arm_poses.py`.

## Keyboard

Both scripts wait for Enter before they move anything. Keys go to the terminal.

```bash
python3 keyboard_ee_control.py
```

Tap a key for one 5 mm step, or hold it to keep moving.

| Key | Action |
| --- | --- |
| Up / Down | Forward / back (+X / -X) |
| Left / Right | Left / right (+Y / -Y) |
| `w` / `s` | Up / down (+Z / -Z) |
| `o` / `p` | Open / close the gripper |
| `i` | Print the gripper's pose |
| `h` | Hold the arm where it is now |
| `q` or Esc | Quit |

`--control-frame tool` makes the steps follow the gripper's own axes instead of the base's.

```bash
python3 keyboard_joint_control.py
```

| Key | Action |
| --- | --- |
| `1` to `6`, or `[` / `]` | Select a joint |
| Up / Down, `w` / `s`, or `+` / `-` | Move it by 4° (the gripper by 5 out of 100) |
| `p` | Print the joint positions |
| `h` | Hold the arm where it is now |
| `q` or Esc | Quit |

## From another program

```bash
python3 external-controller.py
```

After you press Enter, it listens on `127.0.0.1:8765` for one client at a time. Send one command per line; each is
answered with `ok` or `error: ...`.

| Command | Action |
| --- | --- |
| `left` / `right` | Keep stepping sideways (+Y / -Y), 5 mm at a time |
| `rest` | Stop |

To try it by hand, run `nc 127.0.0.1 8765` and type the commands.

The arm also stops when the client disconnects. A client that hangs while still connected leaves it moving: with
`--command-timeout-s 1` the arm stops unless a command arrives every second.
