# Changelog

## 1.0.26

- **Fixed: "Teach the AI these laps" did nothing but show an error**, on every track since 1.0.8. Laps you already recorded are still there: press the
  button again and build the track again.
- **Fixed: teaching the AI on a track that came without a racing line** also stopped with an error.
- **Fixed: the AI's driving line ran down on the flat apron in the corners of some ovals**, like North Wilkesboro and Hickory. The line now stays on the
  banking. Build those tracks again to get it.

## 1.0.25

- **New in the Track Line Editor: crowds in the grandstands.** From Primetime's newest Track Line Editor. The grandstands show in magenta on the map, and
  people you add sit on the seats. **Fill all grandstands** fills every stand with one click. **Add crowd picture** gives a track without a crowd its own
  crowd picture (.dds), and **Fix crowd colours** is for crowd pictures that look pale in the game. Adding a crowd picture makes the track's zip a lot bigger.
- **More grandstands are found**, on many NR2003 tracks too. Tracks you built before need to be built again for that.
- **Fixed: long track names hung out of their box** on Heat 5's track select screen. A name that is too long is now made just small enough to fit. Build a
  track with a long name again to get it.
- **New: Add desktop shortcut**, under the version number on the home page.

## 1.0.24

- **Fixed: some tracks would not build because of their pit lane.** When the pit lane left the track, looped through the paddock and hooked back on itself,
  like at Wall Stadium, the build stopped with a pit road error. The studio now draws a clean lane through the paddock that Heat 5 can follow, with the
  stalls on pavement. Small paddocks hold fewer stalls, so races there can have fewer cars.
- **Fixed: a note in the track checks covered the "Go to the line" button.**

## 1.0.23

- **New: pit road warnings on every new track.** Just before the pit entry the game now shows the PIT ROAD SPEED message, and your spotter warns you if you
  come in too fast, like on Heat 5's own tracks. Tracks you built before need to be built again to get it. A few tracks where the pit lane has no road of
  its own before the entry go without.
- **New in the Track Line Editor: Speed Up AI in a Turn.** Set how many % faster, press the button and click the corner on the map. The AI brakes a little
  later there and carries more speed out. It works like Slow AI in a Turn, the other way round. Too much and the AI can run wide or hit the wall, so go up
  a little at a time. From Primetime's newest Track Line Editor.

## 1.0.22

Your projects always show.

- **Fixed: Projects could not be seen on smaller screens** or with a high Windows display scale. The boxes above pushed the list off the bottom of the
  window, and there was no way to scroll to it. The left side of the home page now scrolls.
- **Fixed: the Projects list could be empty** when a single project was damaged, for example because the PC shut off while it was saving. The other projects
  now always show, and the damaged one is repaired when its track files are still there.
- **New: "Projects missing?"** next to Projects on the home page. Projects are kept inside the Track Studio folder, so a studio downloaded again into a new
  folder starts empty. The button finds projects in your old Track Studio folder and copies them over. The old ones stay where they are.

## 1.0.21

Better pit roads, and AI speed for every single corner.

- **New: corner by corner AI speed**, in the AI & racing line step. Click a corner to fly to it, then make the AI faster or slower there with a slider.
- **Fixed: pit road in the wrong place** on some Assetto Corsa tracks, like Montreal. The pit boxes could run off pit road and into the first corner.
  This started in 1.0.17. **Import the track again** to get the fix, building the old project again is not enough.
- **Fixed: pit boxes in the grass or behind a barrier.** Many tracks have fewer than 40 pit boxes, so the studio adds more. The added ones now only go
  where pit road is paved and clear of walls. A track with a short pit road can get fewer boxes, and then has a smaller field.
- New check: the Pit road step tells you when the pit lane lies on the race track instead of on pit road.

## 1.0.20

Fix a finished track, and water that was grass.

- **New: the Track Line Editor.** A tool by fellow Heat 5 modder **Primetime**, built in with their permission. It changes a track after it was built, without building
  it again. Open it from the home page (**Fix a finished track**), from a track under Finished tracks, or from the Build step when a build is done.
- **Slow AI in a Turn**: the AI is too fast in one corner? Slow only that corner; the rest of the lap keeps its speed.
- **Draw Blocking Wall**: a hole you can drive through? Close it with an invisible wall. The wall is saved in the track itself, so there is nothing else to install.
- Move the AI line, pit road and pit stalls, place TV cameras, fix or add crowd, set night lights and more.
- Save puts your changes in the track's zip: add the zip again in the Mod Manager. The track as it was built is kept, and one button goes back to it.
- Building the project again makes a new track. The editor then offers to put your lines and walls back.
- **Fixed: a track's own water was covered with grass** on some NR2003 tracks (St. Petersburg's bay, the ocean at Daytona Beach). The studio puts grass under
  a track where NR2003 has nothing; it now leaves that open where the track has its own water, with an edge that follows the shore. **Import the track again**
  to get this. Buildings and trees that stand at the height of the land keep ground under them.
- What's new also comes up at your very first start.

## 1.0.19

The update itself, and the gears of your own car.

- **Fixed: updates broke off when the studio was started with `Heat 5 Track Studio.exe`.** The new files arrived, but the exe disappeared from the folder and
  the old version number stayed. This version finishes such an update by itself. **Is your exe gone? Start `Heat 5 Track Studio.bat` in the same folder once:**
  it brings the exe back. Projects and finished tracks were never touched.
- **Fixed: your car kept the base track's gears** on tracks that need other ones; only the AI cars got them. On short tracks you were geared too long, on fast
  ones you ran into the rev limiter. Your car and the AI now get the same. **Build a track again** to get this. A setup you saved yourself stays as it is.
- What's new also comes up after an update when you have no projects yet.

## 1.0.18

Pit road again, and you see what an update brings. Build a track again to get the pit road fixes.

- **Fixed: the crew's pit boxes stood on the cars** on tracks whose pits are on the other side than on the Heat 5 track they are built on (pits on the right
  on a base with pits on the left, or the other way round). Boxes, crew and fuel side are now on the right side. **Tracks like that have to be built again.**
- **Pit boxes that can't stand where the game puts them are left out:** those that would reach into a car parked beside a bend, onto the race track or
  into the way down pit road, and those inside a building. The crew still works there. The small plugin is 2.13.0.
- **More room beside the parked cars.** On some tracks one stall further back than the rest brought the whole field within half a metre of the
  parked cars, and on narrow pit roads it did not move over to the free side. Both are fixed.
- **Cars parked too close to a wall** or on the edge of the race track move up to 3 m along the row, or their stall is left out.
- **Pit road beside the track with the boxes in between** (short ovals): the row starts further on, where the cars coming in no longer cut across it.
- **The way out of the pits** keeps off the wall: on a few tracks the AI's line and lane ran so close to it there that every car leaving the pits rubbed along it.
- **A sharp turn on the way out** is driven round: AI cars cut across the grass there and hit the wall on the other side of the track.
- **Things parked on pit road** (scooters, carts, crates) no longer stop the field: their tops counted as ground, and every car pushed against them.
- **The pace car** no longer stands beside a sharp turn of pit road.
- Still open: on a few tracks with a very narrow or twisting pit road (tight street circuits above all) cars can still touch walls or queue.
- **New: What's new.** After the studio has updated itself it shows the notes once: this version's and those of every version before it.
- The version number at the top right of the home page is now a button: it opens the notes of this version and all the ones before.

## 1.0.17

Pit road. Build a track again to get these; import it again where a line says so. Checked in built tracks and in offline races with full fields, not yet
in the game.

- **Fixed: pit boxes that didn't count.** On about one track in seven the pit entry was set after the first boxes or the pit exit before the last ones: cars
  stopped there and the game didn't take it as a stop, or never let them out. Both are now placed the way Heat 5's own tracks have them. In our offline
  races Paris GP went from 40 of 63 stops done to 101 of 101.
- **Fixed: cars stuck at narrow gaps.** Where pit road goes between wall ends that are close together, or into a narrow road between walls, the ends are moved
  back in the collision and the way in is a funnel. The wall still looks the same, so a car can clip its first metres. A pit road that is under 5.5 m wide all
  along stays slow; the build log says so.
- **Fixed: AI cars turned round after a pit stop and drove against the race** where pit road leaves out a sharp corner (Spa's Bus Stop, Paul Ricard, Curitiba).
  The small plugin these tracks carry (2.11.0) has them find the racing line again as they leave the pits.
- **Pit road that starts or ends behind a wall** is led on along the track to where cars can reach it, and the exit road is long enough to get past the wall
  beside it (NR2003 tracks: import again).
- **Pit road recorded on the race track** while the boxes are behind the pit wall (Montreal) is laid beside the boxes.
- **Pit boxes are left out where cars can't use them:** right at the pit entry, behind a narrow gap, on both sides of a sideways step, past the pit exit, or
  where the parked car would stand in the way. Some tracks have a smaller field because of it.
- **The pace car** no longer stands in a narrow pit exit or on the other side of the track.
- The AI's way down pit road keeps clear of walls: fewer scrapes, fewer queues.
- **Fixed: grey grass and white gravel** on some Assetto Corsa tracks (Sepang). The studio left out half of the colour of one kind of ground. Building again is
  enough; import again to see it in the 3D view too.
- **Fixed: grass tufts** were made again for every row of trees (Brno's build took over 4 minutes longer), and never on tracks without such rows.
- Fixed: guard rails of corrugated steel could be left without collision, and cars could fall through gaps in the ground beside the road.
- Fixed: on tracks with more than 190 m of climb the ground was missing at the top.
- Fixed (import again): an Assetto Corsa track with a damaged surfaces.ini could become a dirt track without pit stops (Mid-Ohio).

## 1.0.16

Heat 5 staying on a black screen at start with a track from 1.0.14 or 1.0.15 installed.

- **Fixed: Heat 5 stays black at start.** The small plugin some tracks carry (H5TrackStudio.TrackAI.dll 2.6 to 2.8) loaded the game's code before the
  game was ready. 2.9.0 waits for the game, and if anything in it fails the game goes on without it. Tracks from 1.0.13 and older are not affected.
- **You don't have to build every track again.** H5 Core uses the newest plugin of all installed mods, so one track built with 1.0.16 covers the others. Or
  unzip Heat5_Black_Screen_Fix.zip from this release into Heat 5's Mods folder.
- Fixed: on a pit road with a narrow exit the pace car could be parked in it, and everyone who had stopped queued behind it. Build the track again.

## 1.0.15

The studio's window staying black on some PCs.

- **Fixed: a black window.** On some PCs (two graphics chips, an old graphics driver) the page never reached the window. The studio now looks at its
  own window after it opens. If nothing shows, or the 3D view doesn't work, it opens again drawn in another way and keeps the one that works.
- **New: "Black window - start here.bat"** next to the .exe goes to the next way by hand, in case the studio doesn't notice.
- The window writes a log (studio.log in %APPDATA%\H5TrackStudio2), so a problem can be looked into.
- The first start says what it is doing from the first second. Its text window used to stay black for a while.

## 1.0.14

Night races, all four series on dirt, tracks with a bridge, and fans on Assetto Corsa tracks, plus fixes from trying well over a hundred NR2003
downloads. Build a track again to get them; import it again where a line says so. Checked in built tracks and offline races, not yet in the
game: the night light, racing on dirt and the bridges still have to be seen there.

- **New: Day or night** (Track details step). *Night* races the track under lights: practice and qualifying in the evening, the race from dusk into
  the dark, with the same hours, skies and floodlights Heat 5's own night races use. It works on every base track, road courses too. The track's
  lamps glow. *Day and night* puts both in one zip: two tracks in the game, the second with Night after its name.
- **New: Cup, Xfinity and Trucks on dirt.** A dirt track used to race in the Dirt series alone. Now it is in all four series, with the game's own dirt
  physics: up to 40 cars, 24 in the Dirt series. There are no pit stops on dirt, as on the game's own dirt tracks.
- **New: tracks with a bridge.** Where a lap crosses over itself (Suzuka, Oran Park), both roads now work. Before, the bridge had a gap beside the
  racing line, or cars were thrown up onto it from the road below.
- **New: fans in the seats on Assetto Corsa tracks.** AC keeps most of its spectators outside the track model and scatters them over the stands itself, so
  ported tracks had empty stands. They come over now, sitting and standing where AC puts them, with AC's own pictures (Assetto Corsa has to be
  installed for those). Import the track again to get them.
- Fixed: NR2003 grandstands, bridges and boards missing because the reader refused their files: EuroSpeedway's main grandstand, the bridge at Nelson
  Ledges, stands at Mallala and Le Mans 2006. Import the track again.
- Fixed: empty stands on NR2003 tracks that list a crowd for practice and qualifying only (The Bend, Monza).
- Fixed: a painted sky on the horizon pictures of NR2003 tracks stood in front of Heat 5's own, also at night. It is cut away along the skyline.
- Fixed: 3D trees made from pointed firs came out round.
- Fixed: luxury suites over the grandstands missing on some NR2003 tracks. They are called skybox there and were taken for a sky.
- Fixed: dirt with a near black texture (Bristol's night dirt) looked like scales once it was made light enough for Heat 5.
- Fixed: signs near a wall that showed half and mirrored from behind. They are whole now and read the right way round.
- Fixed: rows of trees on NR2003 tracks hanging in the air where their lower half only showed from behind (Rouen).
- Fixed: lane lines painted into a road picture came back as small white dashes all over the road.
- The checks tell you when a track has lights of its own.
- Fixed: the pace car stood on the track of some short ovals with a short pit road, and the field piled up on it.
- Fixed: a hole in the road where a banked corner is made of wide pieces. The studio took one for a bridge.
- Fixed: walls missing all over an NR2003 track because of one broken object far away in the download.
- Fixed: cars rubbing along an NR2003 wall could be stopped dead by the end of a wall piece hidden inside it.
- Fixed: thin blades of grass standing out into the road like walls beside wide slopes.
- Fixed: cars clipping the end of a pit wall in a tight pit entry, stopping there one by one with the field queued behind them.
- NR2003 buildings with plain colours instead of pictures keep their colours. They were all the same grey.
- Houses and sheds near the track are solid.
- Fixed: some early NR2003 tracks (Rouen) didn't import.
- Fixed: a build error on tiny ovals whose pit lane is longer than a lap.
- Fixed: very detailed tracks could run out of memory while their walls were checked.
- The build warns when most of the way into the pits can't be used because it runs close to another corner.
- A download that is only an installer (.exe) now says so when you open it.
- NR2003 downloads that bring a "shared" folder get its pictures and objects.
- NR2003 tracks whose horizon pictures aren't in the download get their own grass far out instead of plain grey.
- Dirt ovals: the AI's line keeps clear of the inside wall and the ends of the pit wall.
- An NR2003 download without its AI line files now says so.
- Fixed: on some tracks the whole field drove beside the pit lane, scraped along a wall and missed its stalls. One stall nearer to the
  lane than the others was enough to cause it.
- Fixed: .rar downloads Windows can't open. The studio uses 7-Zip for them if you have it, and tells you if you need it.
- Assetto Corsa tracks with neither an AI line nor start places get a lap worked out from the road. One without a pit road still needs it drawn.
- Fixed: cars scraped along the wall in narrow pit entries and the field queued behind them.
- Fixed: a pit lane drawn through a wall now goes round it along the road, and tight pit bends are taken wider.
- Fixed: the start of a pit lane could be left out where another part of the track runs close by, so cars drove into the pit wall.
- Concrete barriers with open slots and posts above them are closed with a smooth face, so cars have nothing to catch on.
- The build warns about a hairpin too tight for a full field of Heat 5 cars.
- Fixed: hay bales you could drive through.
- Fixed: gaps in the ground beside a bank where a car could fall through.
- Fixed: a plain light ground around NR2003 tracks whose grass picture has an unusual name.
- Crowds and trees whose picture is missing from an NR2003 download are left out instead of standing there as grey boards.

## 1.0.13

A build error on pit roads with open tarmac, and invisible tree walls. Build a track again to get the fixes. Checked in a built track and an
offline race, not yet in the game.

- **Fixed: "the pit lane never gets clear of the racing surface"** on tracks with open tarmac between the track and pit road. The track's edge now
  ends in front of pit road there. A pit lane that lies on the racing line itself is pointed out before the build.
- **Fixed: invisible walls where a track has trees painted on its walls** (many NR2003 road courses). Each piece of such a wall was turned into a
  single 3D tree and the rest of it stayed solid with nothing drawn. These walls now keep their own picture.

## 1.0.12

Fix buttons, pit stalls and pit roads, missing barriers, and much less memory for big tracks. Build a track again to get the fixes. Checked in
built tracks and offline races, not yet in the game.

- **Fixed: a warning stayed after you pressed Fix.** The fix was made, but the page didn't run that check again. Warnings now also update after
  every edit and undo. Warnings the studio can't put right by itself say what to do.
- **Better pit stalls.** Every stall is tested: ground under the car, nothing above it, no wall at the car or in its way out. Stalls that fail are
  moved or left out, and all stalls stand in one row on one side of pit road. A track with little room can get fewer stalls, and then has a
  smaller field.
- **AI pit stops work on more tracks.** Pit road is laid out for the line Heat 5's AI drives past the stalls, clear of the far wall, and a pit
  entry that goes straight past a chicane is kept. Pit roads with a tight hairpin can still jam (Magione); the build log warns about them.
- **Fixed: barriers you could drive through,** such as a rail that crosses the start line, or a rail that stood behind an invisible wall.
- **Fixed: a build could use up all the memory and freeze the PC.** The studio now has a memory limit: a step that needs too much stops with a
  message, or goes on more slowly. Some tracks need far less memory (Zolder 2017: over 9 GB before, under 4 GB now).
- **Very long tracks build,** such as Le Mans. Collision away from the road is made simpler to fit what Heat 5 can hold.
- **Assetto Corsa tracks without an AI line** get one made along the road. Import the track again for this, and look at the line before you
  build. It can go wrong where the track crosses over itself.

## 1.0.11

Walls on NR2003 tracks, and AI pit stops. Open an NR2003 track you already have: the checks offer to put its walls right with one click. Then
build it again. Checked in built tracks, a preview that draws like the game, and offline races, not yet in the game.

- **Fixed: invisible walls on NR2003 tracks.** Along one side of the track the walls, fences and guardrails were solid but not drawn, on road
  courses and ovals.
- **Fixed: wall pictures upside down on NR2003 tracks.** Adverts, fences, guardrails and tree lines on the right of the track stood on their
  heads, and some walls had their two sides swapped, so their adverts looked away from the track.
- **Fixed: AI cars jamming on pit road** on most tracks. They used the pit lanes of the base track, which on many ported tracks ran into a wall.
  A few tracks with a tight pit road can still jam (Magione, Monza 1966 junior).
- **AI drivers now pit on tracks whose pit road is on the other side than the base track's,** such as short tracks with their pits outside.
- Pit stalls that stood closer together than a car is long are laid out again.
- Barriers, tyre stacks and grandstands near the track that were drawn but had no collision are solid now.
- Narrow cracks between pieces of ground near the track are closed; a wheel over one found no ground.
- Assetto Corsa: a layout that has no folder of its own (Long Beach 2024) finds its AI line and cameras; very finely modelled walls no longer
  make a track too big to build (Coronado).

## 1.0.10

Better looking tracks: trees, roads and grass. Build a track again to get the new look; import it again to also get Assetto Corsa's CSP trees.
Checked in a preview and in the built files, not yet in the game.

- **3D trees.** Flat picture trees near the track are rebuilt with a round trunk, branches and a full crown, made only from the track's own tree
  pictures. Assetto Corsa tracks that come with CSP 3D trees now bring those along too. Trees far from the track stay flat to keep the game
  fast. Track details > Trees and grass switches back to the flat ones.
- **Sharper roads and ground on Assetto Corsa tracks.** Road pictures keep their full resolution, the fine detail keeps its colour, AC's gloss maps
  are used, and asphalt, grass and gravel get fine relief. Surfaces without any close-up detail get it from their own picture.
- **Fixed: no close-up detail on road and grass on 11 of the base tracks** (Chicagoland, Darlington, Indianapolis and its road course, Las
  Vegas, Martinsville, Michigan, Richmond, Road America, Texas, Watkins Glen). The build left the detail pictures out there.
- The road's and the grass's grain now stays visible further down the track, and ground is drawn sharp at a low angle.
- Roads and grass that came out nearly black are brighter. Paint and kerbs stay as they are.
- Grass and leaves no longer have a pale, shiny film when you look towards the sun.
- Long, straight grass strips near the track become loose tufts as bright as the ground they stand in, and stay off the road.
- **Fixed: "the project is open in another studio" when no other studio is open.** After a crash the project could stay locked for good. The
  studio now checks that the other studio is really still running, and the message has a **Take over** button.
- A studio window whose project was taken over by another window can't write into it any more.

## 1.0.9

- **Fixed: "NASCAR Heat 5 was not found"** when the game is in a Steam library that Steam's own list doesn't name (for example
  `D:\SteamLibrary`). The studio now looks for Steam libraries on every fixed drive.
- **New: choose your Heat 5 install yourself**, on the home page or in the Build step. It takes effect at once, and works when the
  game wasn't found or when you have more than one copy.
- The studio warns when "Finished tracks go to" is set inside the Heat 5 game folder: it only makes a zip, which the Heat 5 Mod Manager
  with H5 Core adds to the game.

## 1.0.8

About 130 more NR2003 and Assetto Corsa tracks put through the studio, and the ones that built raced three times each in an offline simulator.
Build a track again to get the racing fixes, import it again for the import fixes.

- **New: dirt tracks.** A track whose racing line runs on dirt goes into Heat 5's own Dirt series, with its dirt cars, dirt physics and AI, up
  to 24 cars (32 in truck races) and no pit stops. It is recognised at import; "Racing surface" in Track details changes it. The AI's lap times come
  from Heat 5's own dirt tracks, its cars' settings from the one closest in lap time and banking. Raced in the offline simulator only: how the car feels in the game is not tested yet.
- **Fixed: a crash when the race loads** on short tracks whose pit road lies far from the track ("pitlane lonidx seems to go in reverse":
  Rocky Mountain Raceways, Monadnock). The studio now counts such a pit road exactly as the game does; it finds a layout that
  works, or says what is wrong instead of building a track that crashes.
- **Ovals: far fewer cars off the road.** The AI's lanes are no wider than on Heat 5's own ovals and are led in gently where the road
  narrows or an outside wall begins (Altamont, Chicago Motor Speedway).
- **Fixed: cars stopping dead on an open straight** on Assetto Corsa tracks whose road is laid in thick slabs (Estoril).
- **Fixed: cars stopped by grass.** Modelled grass that a track's physics marks as solid is left out of the walls (Estoril: 78,000 strips,
  some at the inside of a corner).
- Fixed: walls with very many small pieces were split into more parts than the base track has room for, and the build stopped.
- Where a track crosses over itself, the upper racing line keeps its height over the opening in the bridge.
- Assetto Corsa: a track whose whole road carries a kerb effect is read as road (Le Mans).
- NR2003: more track files can be read (Williams Grove, Road Atlanta, La Crosse, Thunder Road, Mid-Ohio 2019), and a narrow strip of
  asphalt between painted run-off no longer stops the build (COTA 2021).
- **First start: a folder path that is too long for Windows** (for example inside Steam's game folder) is now said right away, with what
  to do, instead of the set-up failing halfway.
- A track that crosses its own pit road (Chicago street course) is refused with a plain message: Heat 5 can't have one.
- Known limits: a track that crosses over itself (Suzuka) can still jam at the crossover, since Heat 5 has one ground level, and very tight
  street circuits (Monaco, Detroit, Adelaide 2016) still pile up with a full field.

## 1.0.7

Tested by building and racing more than 90 Assetto Corsa and NR2003 tracks, ovals and road courses, with 24 to 40 AI cars each in an offline
simulator, most of them three times with different field sizes
(**build a track again** to get the racing fixes, **import it again** for the import fixes).

- **Fixed: a crash when the race loads** on some tracks whose pit lane runs beside the start / finish line ("pitlane lonidx seems to
  go in reverse", found on a Kansas track).
- **Ovals: the AI's speeds and lap times** now come from what Heat 5's own cars do on Heat 5's 23 ovals. On average the predicted lap
  of those tracks is within 2%.
- Ovals: a racing line that pinches in the corners is replaced by a steady arc when that is clearly faster.
- **Street circuits: no more pile-ups at hairpins** (Long Beach, Macau). The AI line swings wide where the road has the room, the lanes
  lead around the inside wall instead of into the pocket behind it, and the pit lane no longer starts before a hairpin it shares
  with the track.
- **Road courses: cars no longer brake for bends that are not there.** The AI drives beside the racing line by the middle of its lane; a
  pit exit, paved run-off or side road used to swing that middle to the side (Fuji, Suzuka, Macau and others).
- **Road courses raced with 40 cars: far fewer standing fields.** Lanes are as wide as on Heat 5's own road courses (Silverstone National,
  Zandvoort), the line keeps more room from the end of a wall (Nuerburgring sprint) and the AI slows for a crest that would lift
  the cars.
- **Fixed: cars swerving into the infield at the green flag** on wide ovals whose pit road joins the track along the outside wall. The
  start / finish line ended in the middle of the road there, so the inside row never crossed it (Illiana: most of the field stood;
  now none).
- **Fixed: every car left of the line thrown off the road under a footbridge** (Road America). A large bridge piece marked as ground
  stayed in the collision when its middle lay beside the road.
- **Tracks that cross over themselves** (Monza 1966): Heat 5 drives on one level only, so the bridge is open beside the upper racing line
  where the road below passes, and nowhere else. The build log says so. A slow or spun car up there can drop to the lower road. A road
  beside a lower pit lane or behind a retaining wall is not taken for a crossover.
- **Street circuits: the start no longer lines up round a hairpin.** Where the starting field would reach back through a very tight
  corner, the green flag point moves up to the line and the field is capped to the cars that fit (`max_cars`, Long Beach: 28).
- **NR2003 tracks with all files loose and no .dat** import now (Auburndale).
- **Safer unpacking of downloads:** a file name inside an archive can never be read as a command option by the unpacker.
- **.7z downloads whose model files are marked as folders** unpack completely now (Chicago street course: its four biggest models
  were missing, "no racing-surface collision").
- **Fixed: another crash when the race loads,** on short tracks whose pit road loops round the outside (Bowman Gray).
- **Launcher finds Windows PowerShell even when it's missing from PATH** (fixes "Could not start Windows PowerShell: The system
  cannot find the file specified"). If your launcher shows that error it can't update itself: download this release again.
- Very narrow old pit roads between two walls build now (Silverstone 1967).
- Bumpy asphalt is no longer taken for gravel, and road meshes with misspelled names are recognised when the AI line runs on them.
- Tracks with more materials than the base track has room for keep all their objects.
- Something drawn over the road no longer stops the build when the build removes it from the collision itself.

## 1.0.6

Tracks follow the H5 Core modder's guide more closely (**build a track again** to get this):

- Gearing and field size are now H5 Core's own settings in the track's `slot.txt` (`rear_end.<series>`, `max_cars`). Most tracks
  no longer bring a plugin dll at all.
- The plugin is only added when a track needs something H5 Core has no setting for: changed passing or AI grip, or laps on a tank and
  a set of tires on a track much longer or shorter than its base track. It leaves the game alone unless an installed track uses it.
- These settings need an up-to-date H5 Core (H5TL.Plugins 1.3.10 or newer). The build warns when the one in your game is older.

**Crashes when any race loads, even with another mod:** that is the plugin from tracks built with 1.0.0 - 1.0.2. Build those tracks again
or remove them all. While one is switched on, its old plugin can still be loaded.

## 1.0.5

Tested by running 41 NASCAR Racing 2003 tracks and more than 30 Assetto Corsa tracks through import, checks and build. For the import
fixes, **import the track again**.

Builds that stopped or could crash the game:

- Fixed: "ground collider ... only 94% facing up". Thin kerb and edge triangles could end up upside down.
- Pit roads **outside the track** or away from the start / finish line now build (Chili Bowl, Slinger, Wall Stadium). The build log
  warns when the AI cars will not find such a pit road: they drive the race, but do not pit there. You can.
- Fixed: many "lonidx goes in reverse" stops, and tracks where that problem was not seen before the game crashed on it.
- Fixed: tracks with two pit roads (Bristol) and with a second row of pit stalls.
- Fixed: hairpins and tight kinks were refused although the game can drive them.
- Fixed: TV cameras inside steep banking, "not enough free render objects", and a build that never ended on a track with very many
  materials.
- A base track that doesn't suit the track (an oval base for a road course) is now reported with a fix, instead of a crash.

- Fixed: detailed tracks built on Gateway, Texas, Auto Club or Canadian Tire could miss part of their road: cars fell to the ground
  below it. **Build those tracks again.**
- Fixed: tracks with a lap over 2:30 could crash when the race loads. **Build those tracks again.**
- Fixed: a race on a track whose pit road starts just after the start / finish line could crash at the start.
- Assetto Corsa pit roads: one that is only a copy of the racing line, or missing, is replaced where there is room ("Fix everything I
  can"); one that is longer than a lap is cut; one squeezed against the pit buildings (many 1960s tracks) moves off them.
- Small kinks in the racing line are smoothed instead of stopping the build.

AI drivers, faster and cleaner on the first build (**build the track again**, no laps of your own needed):

- Road courses: the AI brakes later and harder, the way it does on Heat 5's own road courses, and laps faster.
- Fixed: cars stopped dead at kerbs, under wall tops and at tyre stacks or posts beside the racing line. On street circuits the whole
  field could jam on lap 1.
- Fixed: the AI's lanes could reach through a wall, and its line could run too close to one.
- Fixed: on tracks built on Charlotte or the Charlotte Roval the AI drove up to 5 m beside its line.
- Fixed: a pit road that starts far up the straight made cars that pit slow down on the track.
- Road courses: the AI's line and lanes leave room for the way Heat 5's AI cuts slow corners, so turn 1 stacks up far less.
- Tracks marked as ovals that turn both ways are taken as road courses.

Superspeedways and race numbers (**build the track again** to get these):

- A superspeedway always gets pack racing now: the restrictor engine and body, draft partners and superspeedway AI of Heat 5's own
  Daytona or Talladega. Detailed ones could end up on another base track without it; if one really doesn't fit, the build says so.
- Superspeedways that the source calls a plain oval are recognised, today's Atlanta included.
- Laps on a tank and on a set of tires, and the lap time behind the speed rating (Auto difficulty), now fit the track's own length.
  They were the base track's: on a 1.5-mile track built on Daytona the AI cars pitted far too early.

NR2003 import:

- Fixed: the far ground could hang over the track like a ceiling (Atlanta 2022).
- Fixed: many textures had wrong colours, wrong transparency or were black. Projects imported before can read them again with
  "Fix everything I can".
- Fixed: models that were left out (video screens, lamps, models with padding), broken lighting on some models.
- TV cameras: all of them are read now, from the right file.
- The racing surface, grass and pit side are recognised better.

Assetto Corsa import:

- Ovals are recognised as ovals and get oval speeds and an oval base track.
- When the track's AI line leaves the road and an older copy of it beside it does not (Monaco 2019), the older one is used.
- Concrete racing surfaces (Nashville) are race track now, not run-off.
- Models placed by the track's models.ini stand where they belong.
- Drag strips and hill climbs say that Heat 5 needs a closed lap.

Also: loading screen and menu pictures show the whole ground, and the checks run faster.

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
