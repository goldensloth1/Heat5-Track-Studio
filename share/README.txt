HEAT 5 TRACK STUDIO
===================

Turns Assetto Corsa and NR2003 tracks into NASCAR Heat 5 add-on tracks (H5 Core mods).


WHAT YOU NEED
-------------
- Windows 10 or 11
- NASCAR Heat 5 (Steam)
- The NASCAR Heat 5 Mod Manager with an up-to-date H5 Core (to drive the tracks you make; get it from the Discord: https://discord.gg/n9J3e5tTqw)
- Internet the first time you start the studio (see below)

Nothing else. You don't need to install Python or anything yourself.


START
-----
1. Unzip this folder anywhere (a path with spaces is fine).
2. Double-click "Heat 5 Track Studio.exe" ("Heat 5 Track Studio.bat" does the same).
   Windows may say it "protected your PC" because the program is new: press More info, then Run anyway.

The first start sets itself up: it downloads Python from python.org's official package (the studio checks it is signed by the
Python Software Foundation) and the parts the studio uses, all into the "runtime" folder next to the .exe. That takes a few
minutes and a few hundred MB. Every start after that is quick. If you already have Python 3.12 to 3.14 with these parts,
it uses yours and downloads nothing. Delete the "runtime" folder to set it up again.


MAKING A TRACK
--------------
1. Home page: drop a track download (.zip / .7z / .rar) or a track folder on the window, or pick one from the
   Track Library (tracks already on your PC: Assetto Corsa, NR2003).
2. The editor walks you through the steps on the left. Each step has checks; most problems have a Fix button.
3. Build: the finished track lands in the "Finished tracks" folder (shown on the home page) as one zip.
4. Heat 5 Mod Manager: Mods Folder... > Add zip, pick the track's zip (or send someone the zip). H5 Core puts it in the game at the
   next start. The studio itself never changes anything in the game.


TEST DRIVE & TEACH THE AI (home page)
-------------------------------------
1 · Download lap logger: saves "Track Studio Lap Logger.zip" in your Finished tracks folder. Add it in the Heat 5 Mod Manager
    (Mods Folder... > Add zip) once, together with your track's zip.
2. Start Heat 5, run Practice on the track and drive some clean laps. Your laps are saved in
   NASCAR Heat 5\TrackStudioLaps\ (only on tracks made with the studio).
3. Quit the game, press "2 · My laps & teach the AI", tick the laps you want and press "Teach the AI these laps".
   The AI's racing line and speeds come from your driving; your best lap becomes the Cup lap target.
   It is one step in the project's history, so Undo in the editor puts the old line back.
   Build again and add the new zip in the Mod Manager to race the AI on it.
Untick the lap logger in the Mod Manager's Mods Folder window to stop recording.
The finished track never needs the logger: the AI line is built into the track.


NOTES
-----
- After the first build only what changed is built again: a new name or picture takes seconds, a racing line taught from your laps
  about a minute. Build the track > Build options > Full rebuild builds everything again.
- Pit stalls: a pit lane too short for a full field gets as many stalls as fit, and races there are capped to that many cars.
- Car setups: cars start from the base track's own setups, geared for your track's top speed (Track details lets you change it).
- Bridges, banners and gantries over the road are taken out of the collision so cars can't be thrown up or flipped under them.
- Career and Championship: a new track takes a free race in the Cup, Xfinity and Truck regulation seasons by itself. To pick the race
  (or when a season has no free race), use Career Tracks... in the Heat 5 Mod Manager: pick the season, choose the track for a race,
  Save, then start a new season. Championship's own track list has it too.
- Assetto Corsa tracks made for Custom Shaders Patch (CSP): the studio reads the track's CSP config and brings over what Heat 5
  can show by day (swapped shaders and textures, changed materials, extra or hidden models). Night lights, rain, 3D grass and
  animations can't be shown in Heat 5; the import log lists what was left out.
- Your own projects are in the "projects" folder next to the .exe. Updates keep it.
- The studio never changes the game: it only reads the stock tracks it builds on and the laps the logger saved.
- Problems: the window shows the error; starting the .bat shows the full text.
- The window stays black: the studio notices that by itself, closes after some seconds and opens again, drawn in another way. If yours stays
  black, close it and double-click "Black window - start here.bat". Still black: close it and start that file once more. Each time it uses
  the next way and keeps it (the last one opens the studio in your web browser). A new graphics driver often cures it as well.
  What happened is in studio.log: press Windows+R, type %APPDATA%\H5TrackStudio2 and press Enter. Send that file if you ask for help.


UPDATES
-------
Every start checks https://github.com/goldensloth1/Heat5-Track-Studio for a new version. When there is one, it downloads it,
checks it against the checksum GitHub lists for it and installs it before opening. Your projects, finished tracks and settings
are kept. No internet: it starts the version you have. To turn updates off, put an empty file named no_update.txt next to the .exe.


CREDIT
------
Heat 5 Track Studio by FIGARO. Free and open source under the MIT License (LICENSE).
If you share it again, or copy any part of it into your own project, please give a little credit with a link to
https://github.com/goldensloth1/Heat5-Track-Studio - it means a lot. Please credit the authors of the tracks you convert too.


DISCLAIMER
----------
A free, fan-made tool. Not affiliated with, endorsed by, or connected to NASCAR, NASCAR Heat 5, 704Games, Motorsport Games,
iRacing, Kunos Simulazioni (Assetto Corsa), Papyrus or Sierra (NASCAR Racing 2003 Season). All names and trademarks belong to
their owners. The studio contains no game files; you need your own copy of NASCAR Heat 5.
