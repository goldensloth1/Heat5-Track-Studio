# Releasing a new version

1. Put the new version in `version.txt` (for example `1.0.1`) and add a section to `CHANGELOG.md` and to `studio/whats_new.md` (what the studio's What's new screen shows).
2. `python -I tools/make_share_zip.py` builds `dist/Heat5TrackStudio.zip` (the release asset the updater downloads).
3. Commit and push, then make a GitHub release whose tag is the version with a `v` (`v1.0.1`) and attach
   `dist/Heat5TrackStudio.zip` under exactly that name:

   ```
   gh release create v1.0.1 dist/Heat5TrackStudio.zip --title "1.0.1" --notes-file notes.md
   ```

Every studio checks `releases/latest` when it starts. A tag newer than its `version.txt` is downloaded, checked against the
SHA-256 GitHub lists for the asset, and installed (the `studio` and `setup` folders are replaced, the top-level files
overwritten; projects, finished tracks, settings and `runtime` are kept). If `requirements.txt` changed, the launcher installs
the new packages by itself.
