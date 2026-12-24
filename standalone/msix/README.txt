MSIX package for the Microsoft Store (Microsoft signs it on publication; no SmartScreen warning).
1. Unpack Predictor2026_2.0_windows.zip into a folder, add AppxManifest.xml and Assets\ from here.
2. makemsix pack -d <folder> -p Predictor2026_2.0.0.0_x64.msix   (makemsix from github.com/microsoft/msix-packaging, built with --pack)
Identity values come from Partner Center > Product identity (Store ID 9NG2Q7QVRGC1).
