<p align="center"><img src="setup/icon.png" width="128" alt="Heat 5 Track Studio"></p>

# Heat 5 Track Studio

**Turn Assetto Corsa and NR2003 tracks into add-on tracks for NASCAR Heat 5, with a 3D editor to check and fix them first.**

Drop in a track, work through the steps, press Build, and you get one zip that you add with the NASCAR Heat 5 Mod Manager.
The studio never changes your game itself.

[**Download the latest version**](https://github.com/goldensloth1/Heat5-Track-Studio/releases/latest) ·
[**Join the Discord**](https://discord.gg/n9J3e5tTqw) · [Changelog](CHANGELOG.md) · [Credits](CREDITS.md)

---

## What it does

- **Imports** Assetto Corsa tracks (including the Custom Shaders Patch config) and NR2003 tracks: from a download
  (.zip / .7z / .rar), a folder, or the tracks already installed on your PC.
- **3D editor**: see the whole track, the original beside your changes, and every object in the scene. Undo / redo for
  everything.
- **Step-by-step checks** with Fix buttons: surfaces, textures, the AI racing line, pit road and stalls, start line, track
  details, name and pictures.
- **Builds a complete Heat 5 track**: road, walls and grass collision, racing line and AI pace for Cup, Xfinity and Truck,
  pit stalls, menu pictures and logos, Career and Championship support.
- **Dirt tracks** race in all four series, with Heat 5's own dirt physics: up to 40 Cup, Xfinity or Truck cars, 24 in the Dirt series.
- **Safe collision**: bridges, banners and gantries over the road are taken out of the collision so cars can't be flipped
  under them, and walls are made solid from the track side.
- **Fits the game**: short pit roads get as many stalls as fit and the field is capped to match; car setups are geared for
  the track's top speed.
- **Test drive & teach the AI**: drive practice laps on your track, and the AI learns your line and speeds.
- **Fix a finished track** in the built-in Track Line Editor: slow the AI in one corner only, close holes with invisible walls, move
  the AI line and pit road, set cameras, crowd and night lights.
- **Quick rebuilds**: only what changed is built again. A new name or picture takes seconds.
- **Updates itself**: every start checks this page for a new version.

## What you need

- Windows 10 or 11
- **NASCAR Heat 5** (Steam)
- **The NASCAR Heat 5 Mod Manager with H5 Core**, to put your tracks in the game (see below)
- An internet connection the first time you start the studio

You don't need to install Python or anything else yourself.

## Getting started

1. **Download** `Heat5TrackStudio.zip` from the [latest release](https://github.com/goldensloth1/Heat5-Track-Studio/releases/latest)
   and unzip it anywhere.
2. **Double-click** `Heat 5 Track Studio.exe`.
   Windows may say it "protected your PC" because the program is new and unsigned: press **More info**, then **Run anyway**.
   (The .exe only starts `setup\launch.ps1`; its source is in `tools/launcher`. `Heat 5 Track Studio.bat` does the same if you
   prefer it.)
   The first start sets itself up (a few minutes, once): it downloads Python's official package (checked to be signed by the
   Python Software Foundation) and the parts the studio uses, all into the `runtime` folder next to the .exe.
   Nothing else on your PC is changed.
3. **Add a track**: drop a track download or folder on the window, or pick one from the Track Library.
4. Go through the **steps on the left**. Each one has checks, and most problems have a Fix button.
5. **Build**. The finished track lands in your *Finished tracks* folder (shown on the home page) as one zip.

## Putting your track in the game: the Heat 5 Mod Manager + H5 Core

The studio makes the track; the **NASCAR Heat 5 Mod Manager** puts it in the game. The Mod Manager comes with **H5 Core**, the
loader that adds new tracks to Heat 5. You can get it from the [Discord](https://discord.gg/n9J3e5tTqw).

1. Install the Heat 5 Mod Manager and set up H5 Core in your Heat 5 folder, following the instructions that come with it.
2. In the Mod Manager, open **Mods Folder…** and press **Add zip**. Pick your track's zip from *Finished tracks*.
3. Start Heat 5. H5 Core loads the track and it shows up in the track list.

**Career and Championship:** a new track takes a free race in the Cup, Xfinity and Truck regulation seasons by itself. To choose
the race yourself, or when a season has no free race, use **Career Tracks…** in the Mod Manager: pick the season, set the track
for a race, Save, then start a new season.

To share a track, just send the zip. The other person adds it in their Mod Manager the same way (they need an up-to-date H5 Core too, but
not the studio).

## Test drive & teach the AI

1. On the home page press **Download lap logger**. It saves `Track Studio Lap Logger.zip` in *Finished tracks*: add it in the
   Mod Manager like a track.
2. In Heat 5, run Practice on your track and drive some clean laps.
3. Quit the game and press **My laps & teach the AI**. Tick the laps you want and press **Teach the AI these laps**.
4. Press **Rebuild the track now** and add the new zip in the Mod Manager.

Your finished track never needs the logger: the AI line is built into the track.

## Updates

Every time you start the studio it checks this page. When there's a new version it downloads it, checks it against the
checksum GitHub lists for it, and installs it before opening. Your projects, finished tracks and settings are kept.

- No internet? It just starts the version you have.
- To turn updates off, put an empty file named `no_update.txt` next to the .exe.

## Running from the source

```
git clone https://github.com/goldensloth1/Heat5-Track-Studio
cd Heat5-Track-Studio
"Heat 5 Track Studio.bat"
```

The launcher exe is built from `tools/launcher/Launcher.cs` with `tools/launcher/build.sh` (the C# compiler that comes with
Windows).

A git checkout doesn't update itself: use `git pull`. The in-game plugins (`tools/trackai_addon`, `tools/laprecorder`) are
built with `build.sh` against your own copy of Heat 5. Their built DLLs are in `studio/data/plugin`.

## Credit

Heat 5 Track Studio is free and open source under the [MIT License](LICENSE). If you share it again, or copy any part of it
into your own project, **please give a little credit** to FIGARO with a link back here. It's not much to ask and it
means a lot. See [CREDITS.md](CREDITS.md).

Please also credit the authors of the tracks you convert, and respect the terms they released them under.

## Disclaimer

Heat 5 Track Studio is a free, fan-made tool. It is **not affiliated with, endorsed by, or connected to** NASCAR, NASCAR Heat 5,
704Games, Motorsport Games, iRacing, Kunos Simulazioni (Assetto Corsa), Papyrus or Sierra (NASCAR Racing 2003 Season), or any
racing series, team or track. All names, trademarks and games belong to their owners.

The studio contains no game files. It reads the game you own to build on its stock tracks, and it only uses tracks you
supply. You need your own copy of NASCAR Heat 5. Use it at your own risk; see the [license](LICENSE).
