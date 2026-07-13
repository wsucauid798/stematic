from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QLockFile, QStandardPaths, Qt, QUrl
from PySide6.QtGui import QIcon
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtWidgets import QApplication, QMessageBox

from stematic.controller import AppController


APP_USER_MODEL_ID = "Stematic.Desktop"


def _application_icon_path() -> Path:
    return Path(__file__).parent / "assets" / "branding" / "stematic.ico"


def _set_windows_app_user_model_id() -> None:
    if sys.platform != "win32":
        return
    import ctypes

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)


def _configure_application_branding(app: QApplication) -> None:
    icon = QIcon(str(_application_icon_path()))
    if icon.isNull():
        raise RuntimeError("The packaged Stematic application icon could not be loaded.")
    app.setWindowIcon(icon)


def main() -> int:
    os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_EnableHighDpiScaling)
    _set_windows_app_user_model_id()
    # Native file dialogs are QWidget-based, so the app must own a QApplication.
    app = QApplication(sys.argv)
    app.setApplicationName("Stematic")
    app.setOrganizationName("Stematic")
    app.setOrganizationDomain("stematic.local")
    _configure_application_branding(app)

    lock_path = Path(
        QStandardPaths.writableLocation(QStandardPaths.StandardLocation.TempLocation)
    ) / "stematic-app.lock"
    instance_lock = QLockFile(str(lock_path))
    if not instance_lock.tryLock(100):
        QMessageBox.information(None, "Stematic", "Stematic is already running.")
        return 0

    controller = AppController()
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("controller", controller)
    qml_path = Path(__file__).parent / "qml" / "Main.qml"
    engine.load(QUrl.fromLocalFile(str(qml_path)))
    if not engine.rootObjects():
        return 1
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
