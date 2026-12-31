<p align="center">
  <img src="dist/skateit-recomp.png?v=1" width="112" alt="Skate It Recomp icon">
</p>

<h1 align="center">Skate It Recomp</h1>

<p align="center">
  The Wii game Skate It as a native program for Linux and Windows, played with
  a normal controller and Skate 3 style stick controls. You build it on your own
  PC from your own copy of the disc. This repository contains no game code and
  no game files.
</p>

<p align="center">
  <img alt="C++20" src="https://emblem.xdan.cc/badge.svg?label=c%2B%2B&amp;message=20&amp;look=connected&amp;labelColor=%233D3D3D&amp;color=%23F06828&amp;icon=cplusplus">
  <img alt="Python 3" src="https://emblem.xdan.cc/badge.svg?label=python&amp;message=3&amp;look=connected&amp;labelColor=%233D3D3D&amp;color=%23F06828&amp;icon=python">
  <img alt="Platform: Linux and Windows" src="https://emblem.xdan.cc/badge.svg?label=platform&amp;message=Linux%20%7C%20Windows&amp;look=connected&amp;labelColor=%233D3D3D&amp;color=%23F06828&amp;icon=linux">
  <img alt="License: MIT" src="https://emblem.xdan.cc/badge.svg?label=license&amp;message=MIT&amp;look=connected&amp;labelColor=%233D3D3D&amp;color=%23F06828&amp;icon=material-symbols:license">
</p>

<p align="center">
  <img src="docs/gameplay.png?v=1" alt="A kickflip in the native build" width="49%">
  <img src="docs/settings.png?v=1" alt="The settings menu open during a session" width="49%">
</p>

---

This is an unofficial fan project. It is not affiliated with or endorsed by
Electronic Arts or Nintendo.

## You need your own game

The game's code is translated to C++ and compiled on your PC, so nothing runs
without a copy of the disc. Please dump your own, as described in
the [guide from the Dolphin project](https://dolphin-emu.org/docs/guides/ripping-games/).
Don't ask for the game here, and don't share what the build produces: the
finished program contains the game's code.

- Only the PAL release works: game ID `RVSP69`, disc revision 0. Other regions
  contain different code. The setup checks this first.
- Disc images can be ISO, RVZ, WIA, WBFS, CISO or GCZ. An extracted data
  partition (the folder with `sys/main.dol` and `files`) works as well.

## Features

- Flick-It tricks, manuals and grabs on a controller, with Skate 3's layout
- Tricks, pushes, brakes and manuals start right away instead of waiting for the
  previous animation. A switch in the settings brings the original pauses back.
- Late flips, which the game scores and lists in its trick book but shipped
  without a way to do them
- Up to 240 fps at the original game speed
- Widescreen, resolution up to 8 times the Wii's, MSAA and anisotropic filtering
- Controller button prompts in the game's own style
- A settings menu in the game (Esc, or RB + Start)

## Requirements

- A 64-bit PC with OpenGL 3.3
- About 6 GB of free space besides the disc image
- A controller, or keyboard and mouse

## Install on Windows

1. Download the `windows.zip` from the
   [latest release](https://github.com/AquaDanCookie/skate-it-recomp/releases/latest)
   and unpack it.
2. Double-click `setup.bat` and choose your disc image. Dropping the image, or the
   extracted game folder, onto `setup.bat` works too.
3. Start `skateit.exe`.

The setup downloads Python, CMake, Ninja and Clang (about 250 MB) into the
`toolchain` folder next to it. Nothing is installed on the PC, and you can delete
that folder afterwards.

## Install on Linux

Download the `linux.tar.gz` from the
[latest release](https://github.com/AquaDanCookie/skate-it-recomp/releases/latest),
or clone this repository. Install the build tools:

```sh
# Arch, CachyOS
sudo pacman -S --needed python cmake ninja clang sdl3
# Fedora
sudo dnf install python3 cmake ninja-build clang SDL3-devel
```

Clang has to be version 17 or newer. On Debian and Ubuntu, SDL3 is built along
with the game and needs these packages:

```sh
sudo apt install python3 cmake ninja-build clang pkg-config libgl-dev libegl-dev \
  libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxi-dev libxss-dev \
  libxkbcommon-dev libxtst-dev libwayland-dev wayland-protocols libdecor-0-dev \
  libasound2-dev libpulse-dev libpipewire-0.3-dev libudev-dev libdbus-1-dev
```

Then build it from your disc image or extracted folder:

```sh
./setup.sh "Skate It.rvz"
./dist/launch.sh
```

On a 6-core PC the setup takes about four minutes. If it runs out of memory, add
`--jobs 2`. `dist/install-launcher.sh` adds the game to the application menu.

## Controls

| Controller | Action |
| --- | --- |
| Left stick | Steer, spin in the air |
| Right stick | Flick-It tricks. Held part way down or up: manual, nose manual |
| A or X | Push |
| B | Brake. A short tap does a 180 slide |
| LT, RT | Grab |
| LB, RB | Session marker |
| D-pad | Trick sets, gestures |
| Start, Back | Pause, map |
| Either stick in menus | Move the cursor |

Pull the right stick down to set up, or push it up for a nollie, then flick:

- up is an ollie, up-left a kickflip, up-right a heelflip
- a quarter roll along the edge is a pop shove-it, a half roll a 360 shove-it
- a roll that ends on a diagonal is a varial flip, and past the top a hardflip or
  inward heelflip
- a three-quarter roll is a 360 flip (left) or laser flip (right)
- a second flick in the air is a late flip

After a fall, any face button or a flick gets the skater up.

With keyboard and mouse, WASD steers, the mouse is the right stick, Space pushes,
C brakes, the mouse buttons grab, and Enter pauses.

## Settings

Esc or RB + Start opens the menu. Changes are saved to `skateit.ini`.

- **Display** has the window size, fullscreen (F11), VSync, the FPS cap, the
  gameplay frame rate above 30 fps, and the aspect ratio.
- **Graphics** has the internal resolution, MSAA, FXAA and anisotropic filtering.
- **Post-processing** has a switch for each of the game's screen effects.
- **Audio** has the volume.
- **Controls** has the button prompts, deadzone, flick strength, late flips, the
  original trick pauses, how easily the skater falls, and rumble.

Saves are in the `nand` folder.

## Known limitations

- PAL release only.
- Menus stay at 60 fps, because they advance one step per frame.
- Wii Remote speaker sound and the Balance Board are not emulated.
- Menus are operated with a cursor, as on the Wii.
- The Windows version has been run under Wine, not yet on a Windows PC.
- Crashes: please attach `skateit.log` to an issue.

## How it works

`tools/recomp.py` translates the PowerPC code in the disc's `main.dol` to C++,
about 36,000 functions. The runtime in `runtime/` stands in for the console:
memory, threads, the disc, saves, Wii Remotes, the audio mixer, and a renderer
that turns the Wii's graphics commands into OpenGL. More about it is in
[docs/internals.md](docs/internals.md).

## Credits

- The [Skate It decompilation project](https://github.com/zombiedestroyer29/Skate-It-Decompilation),
  whose symbol map helped to find the way through the game's code
- [Dolphin](https://dolphin-emu.org/), whose source documents the Wii's hardware
- [nod](https://github.com/encounter/nod) reads the disc images,
  [SDL](https://libsdl.org/) handles the window, sound and controllers, and
  [Dear ImGui](https://github.com/ocornut/imgui) draws the settings menu

## License

The code in this repository is under the [MIT license](LICENSE). Skate It and
its artwork belong to Electronic Arts.
