"""Track Studio desktop window: the editor in a Qt WebEngine view, with native folder / file dialogs for the server."""
import json
import threading

import os

from PySide6.QtCore import QEvent, QObject, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow
from PySide6.QtWebEngineCore import QWebEngineProfile, QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView

from . import server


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


def run_window(url):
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
    view.setUrl(QUrl(url))
    drops = DropFilter(view)
    view.loadFinished.connect(lambda _ok: drops.hook(view))
    win.setCentralWidget(view)
    win.resize(1600, 950)
    dlg = Dialogs(win)
    server.BROWSE_HOOK = dlg.browse
    win.show()
    return app.exec()
