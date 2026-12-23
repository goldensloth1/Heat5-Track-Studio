# Changelog

## 1.0.4

NR2003 tracks (**import the track again** to get these; projects imported before keep the old walls and decals):

- Fixed: some tracks failed to import with "no reader for class ''" (for example Daytona 2020).
- Fixed: logos and painted lines lay piled up in one place. They are now where the track's author put them.
- Fixed: pictures on walls and fences were turned sideways and stretched.
- Fixed: walls made of several parts were stacked on top of each other instead of standing one after another.

Builds:

- Fixed: tracks with steep banking could not be built, because the top lane was taken for a bridge over the racing line.
- Fixed: superspeedways built on Daytona or Talladega got gears that were far too tall (final drive x0.75). **Build these tracks
  again** to correct the gearing.
- The track's zip no longer contains the full path of the source folder on your PC, only the folder's name.
- Zip and mod folder names use plain letters only (no ® or accents).
- Fixed: tracks with a short pit lane (fewer pit stalls than the base track) could not be built.
- A file held for a moment by OneDrive, an antivirus or the game no longer stops a build; if it stays blocked, the error says so.
- The final check now also looks for broken model data and missing pit stalls, two things that can crash the game.

If you have several tracks built before 1.0.3, building **one** of them again is enough: Heat 5 uses the newest plugin it finds.

## 1.0.3

- Fixed: Heat 5 crashed while loading a race on tracks built with 1.0.0 to 1.0.2. The small plugin inside each track adjusted the
  car gearing in a way the game can't handle. **Tracks built before 1.0.3 need to be built again**: open the track, press Build,
  and replace the old zip.

## 1.0.2

- Fixed: the first start stopped with "Setup stopped: Traceback (most recent call last):" on PCs that already had Python installed
  without the studio's packages. That Python is now skipped and the studio sets up its own.

## 1.0.1

- Fixed: importing an Assetto Corsa track failed with "Permission denied ... unpacked-<name>.kn5" when the track came with a
  Content Manager unpacked-model folder. Those folders are now skipped.
- If Windows really blocks a track file (for example a studio folder inside OneDrive), the error now says what to do.

## 1.0.0

First public release.

- Assetto Corsa (with Custom Shaders Patch configs) and NR2003 track import, from downloads, folders or installed tracks
- 3D editor with step-by-step checks and Fix buttons, undo / redo, the original beside your changes
- Complete Heat 5 tracks: collision, racing line and AI pace for Cup / Xfinity / Truck, pit stalls, menu pictures and logos
- Name & pictures step: rename the track and use your own logos, menu and loading-screen pictures
- Career and Championship support through the Heat 5 Mod Manager's Career Tracks
- Field size capped to the pit stalls that fit; car setups geared for each track's top speed
- Overhead collision (bridges, banners, gantries) removed so cars can't be flipped under them
- Test drive & teach the AI from your own laps
- Quick rebuilds: only what changed is built again
- Updates itself from GitHub releases
- Heat 5 Track Studio.exe launcher with its own icon
