# Privacy And Capture Use

Camera and screen-capture examples must be run explicitly by the user.

Project policy:

- No camera is opened by library import.
- No screen is captured by library import.
- No background capture is started automatically.
- Camera examples print a notice before opening a device.
- Screen overlay examples should show a visible capture/overlay indicator before reading pixels.
- Frames are processed locally.
- No frame is uploaded by this project.
- Example outputs are saved only to the user-provided local path.

When integrating VDM Edge into an application, show an explicit camera or screen permission prompt and a visible capture state indicator. Keep saved frames opt-in.
