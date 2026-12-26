"""Track Studio desktop window: the editor in a Qt WebEngine view, with native folder / file dialogs for the server."""
import json
import os
import subprocess
import sys
import threading

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QIcon, QImage
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow
from PySide6.QtWebEngineCore import QWebEngineProfile, QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView

from . import graphics, server


class Dialogs(QObject):
    ask = Signal(str, str, str)

    def __init__(self, win):
        super().__init__()
        self.win, self.result, self.done = win, "", threading.Event()
        self.ask.connect(self._ask, Qt.QueuedConnection)

    @Slot(str, str, str)
    def _ask(self, kind, title, start):
        if kind == "archive":
            p, _ = QFileDialog.getOpenFileName(self.win, title, start, "Track downloads (*.zip *.7z *.rar *.tar *.tgz *.gz *.xz *.bz2);;All files (*)")
        elif kind == "model":
            p, _ = QFileDialog.getOpenFileName(self.win, title, start, "3D models (*.obj *.gltf *.glb *.fbx);;All files (*)")
        elif kind == "image":
            p, _ = QFileDialog.getOpenFileName(self.win, title, start, "Images (*.png *.jpg *.jpeg *.dds *.tga *.bmp);;All files (*)")
        elif kind == "file":
            p, _ = QFileDialog.getOpenFileName(self.win, title, start)
        else:
            p = QFileDialog.getExistingDirectory(self.win, title, start)
        self.result = p or ""
        self.done.set()

    def browse(self, kind, title, start):       # called from server threads
        self.done.clear()
        self.ask.emit(kind, title, start or "")
        self.done.wait()
        return self.result


def allow_mouse_lock(page):
    """The editor locks the mouse while the view is turned with the right button (so the cursor never leaves the window).
    Qt WebEngine asks the application for that permission and refuses by default: grant it (and only it) for our local page."""
    from PySide6.QtWebEngineCore import QWebEnginePage

    def old_api(origin, feature):
        if feature == QWebEnginePage.Feature.MouseLock and origin.host() in ("127.0.0.1", "localhost"):
            page.setFeaturePermission(origin, feature, QWebEnginePage.PermissionPolicy.PermissionGrantedByUser)

    def new_api(permission):                  # Qt 6.8+: QWebEnginePermission
        try:
            from PySide6.QtWebEngineCore import QWebEnginePermission
            if permission.permissionType() == QWebEnginePermission.PermissionType.MouseLock and \
                    permission.origin().host() in ("127.0.0.1", "localhost"):
                permission.grant()
        except Exception:
            pass
    hooked = False
    try:
        page.permissionRequested.connect(new_api)
        hooked = True
    except Exception:
        pass
    if not hooked:
        try:
            page.featurePermissionRequested.connect(old_api)
        except Exception:
            pass


class DropFilter(QObject):
    """Files and folders dropped on the window (a track zip, a track folder): their local paths go to the page (window.studioDrop),
    which a browser drop cannot give. The web view's inner widget gets the drag events, so every child widget is watched."""

    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.hook(view)

    def hook(self, w):
        w.installEventFilter(self)
        for c in w.findChildren(QObject):
            if hasattr(c, "setAcceptDrops"):
                c.installEventFilter(self)

    @staticmethod
    def paths(ev):
        md = ev.mimeData()
        if md is None or not md.hasUrls():
            return []
        return [u.toLocalFile() for u in md.urls() if u.isLocalFile() and u.toLocalFile()]

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.Type.ChildAdded:
            c = ev.child()
            if hasattr(c, "setAcceptDrops"):
                c.installEventFilter(self)
            return False
        if t in (QEvent.Type.DragEnter, QEvent.Type.DragMove):
            if self.paths(ev):
                ev.acceptProposedAction()
                if t == QEvent.Type.DragEnter:
                    self.view.page().runJavaScript("window.studioDragOver && window.studioDragOver(true)")
                return True
        elif t == QEvent.Type.DragLeave:
            self.view.page().runJavaScript("window.studioDragOver && window.studioDragOver(false)")
        elif t == QEvent.Type.Drop:
            ps = self.paths(ev)
            if ps:
                ev.acceptProposedAction()
                self.view.page().runJavaScript(f"window.studioDrop && window.studioDrop({json.dumps(ps)})")
                return True
        return False


class Watch(QObject):
    """Does the window show the page? Looks at it after loading; when it stays one flat colour (or never loads) the studio starts again with the
    next way of drawing (graphics.py)."""
    LOOKS, EVERY, LOAD_S = 4, 1500, 45

    def __init__(self, win, view, mode):
        super().__init__(win)
        self.win, self.view, self.mode = win, view, mode
        self.fine, self.bad, self.crashes, self.over = False, 0, 0, False
        view.loadFinished.connect(self.loaded)
        view.renderProcessTerminated.connect(self.crashed)
        self.late = QTimer(self, singleShot=True, interval=self.LOAD_S * 1000)
        self.late.timeout.connect(lambda: self.fine or self.next_way("the page did not load"))
        self.late.start()

    def loaded(self, ok):
        print("page loaded:", ok, flush=True)
        if ok and not self.fine:
            self.late.stop()
            self.bad = 0
            QTimer.singleShot(self.EVERY, self.look)

    def look(self):
        if self.fine or self.over:
            return
        if self.win.isMinimized() or not self.win.isVisible():         # nothing is drawn then
            QTimer.singleShot(self.EVERY, self.look)
            return
        import numpy as np
        im = self.view.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
        if im.width() < 50 or im.height() < 50:
            QTimer.singleShot(self.EVERY, self.look)
            return
        a = np.frombuffer(im.constBits(), np.uint8).reshape(im.height(), im.bytesPerLine())[:, :im.width() * 3].reshape(im.height(), im.width(), 3)
        if not graphics.blank(a[::3, ::3]):
            self.view.page().runJavaScript(GPU_NAME, self.shown)
            return
        self.again("the window stays blank")

    def shown(self, gpu):
        """The page is there; the editor also needs WebGL."""
        if self.fine or self.over:
            return
        print("the window shows the page; 3D view:", gpu, flush=True)
        if gpu == "none" and self.mode != "software":
            self.again("no 3D view")
            return
        self.fine = True
        if self.mode != "normal":
            graphics.keep(self.mode)

    def again(self, why):
        self.bad += 1
        if self.bad >= self.LOOKS:
            self.next_way(why)
        else:
            QTimer.singleShot(self.EVERY, self.look)

    def crashed(self, status, code):
        self.crashes += 1
        print("the page's process ended:", status, code, flush=True)
        if self.over:
            return
        if self.fine and self.crashes < 4:
            QTimer.singleShot(500, self.view.reload)
        elif not self.fine:
            self.next_way("the page's process ended")

    def next_way(self, why):
        if self.over:
            return
        self.over = True
        mode = graphics.after(self.mode)
        print(f"{why} (graphics: {self.mode}): starting again with {mode}", flush=True)
        run = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run_studio.py")
        subprocess.Popen([sys.executable, run] + graphics.restart_args(sys.argv[1:]), env=graphics.restart_env(mode))
        QApplication.instance().quit()


GPU_NAME = """(() => { const g = document.createElement('canvas').getContext('webgl2'); if (!g) return 'none';
  const e = g.getExtension('WEBGL_debug_renderer_info'); const n = e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'yes';
  const x = g.getExtension('WEBGL_lose_context'); if (x) x.loseContext(); return n; })()"""


def run_window(url, mode="normal"):
    try:            # its own taskbar button and icon instead of Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Heat5TrackStudio")
    except Exception:
        pass
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("Heat 5 Track Studio")
    icon = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "setup", "icon.ico")
    if os.path.exists(icon):
        app.setWindowIcon(QIcon(icon))
    win = QMainWindow()
    win.setWindowTitle("Heat 5 Track Studio")
    view = QWebEngineView()
    st = view.settings()
    st.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
    st.setAttribute(QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True)
    allow_mouse_lock(view.page())
    watch = Watch(win, view, mode)  # noqa: F841 (lives as long as the window)
    view.setUrl(QUrl(url))
    drops = DropFilter(view)
    view.loadFinished.connect(lambda _ok: drops.hook(view))
    win.setCentralWidget(view)
    win.resize(1600, 950)
    dlg = Dialogs(win)
    server.BROWSE_HOOK = dlg.browse
    win.show()
    return app.exec()
