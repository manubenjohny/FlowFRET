"""A tutorial in a window of its own, to read beside the program."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QTextBrowser, QVBoxLayout


class Tutorial(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.setWindowTitle("Tutorial")
        self.resize(520, 720)
        lay = QVBoxLayout(self)
        text = QTextBrowser()
        text.setMarkdown(Path(__file__).with_name("tutorial.md").read_text(encoding="utf-8"))
        lay.addWidget(text)
        row = QHBoxLayout()
        example = QPushButton("Open example data")
        example.setObjectName("primary")
        example.setAutoDefault(False)
        example.clicked.connect(lambda: main.open_example())
        close = QPushButton("Close")
        close.setAutoDefault(False)
        close.clicked.connect(self.close)
        row.addWidget(example)
        row.addStretch()
        row.addWidget(close)
        lay.addLayout(row)
