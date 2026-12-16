# Controls, Mouse & Keyboard, DualSense & Trainer Guide

---

## 1. Mouse & Keyboard (`CESIUM_CONTROLS=auto|mnk|pad`)

Stock `cesium` only supported keyboard-as-gamepad buttons with no mouse input. Our **Enhanced Fork (v2+)** adds Raw Input (`WM_INPUT`) mouse camera look, mouse triggers, scroll-wheel cycling, PC keyboard key-cap prompts, and customizable `controls.ini` keybinds.

### Capturing & Releasing the Mouse
- In `auto`, an active physical controller takes priority. Keyboard/mouse mapping returns after the last active pad has been idle for 300 ms, or immediately when it disconnects. `mnk` keeps the configured bindings available regardless of past controller input.
- While captured, every sampled button/trigger press reaches the game, also through a hitch: a press and release between two of the game's reads arrives as one press, several as that many (down, up, down, ...), each mouse wheel notch is a press of its own, and a click whose down and up messages arrive together still counts. A press waits up to 1 s for the game to read it, at most 8 per button. This does not change key bindings or extend mouse movement.
- **Capture mouse:** Wait for startup shader compilation to finish, then **left-click inside the game window** (when no controller is active, or anytime when `CESIUM_CONTROLS=mnk`).
- **Release mouse:** Press **`F10`** (opens the settings overlay) or **`Alt+Tab`** out of the window.
- **Toggle capture without a menu:** **`F6`** releases the mouse, or captures it again.
- **Look sensitivity:** while the mouse is captured, each press of **`]`** multiplies it by 1.15 and each press of **`[`** divides it by 1.15, so one undoes the other (0.05 to 10). The new value is saved to `controls.ini` as `sensitivity`.

### Default PC Keyboard & Mouse Bindings

| Action | Default Key / Mouse Button | Xbox Equivalent |
|---|---|---|
| **Move / Steer** | `W` `A` `S` `D` | Left Stick |
| **Camera Look / Aim** | **Mouse Movement** *(or `I` `J` `K` `L` by default; rebindable in F10 → Controls)* | Right Stick |
| **Mouse as Right Stick (minigames)** | Hold `Alt` | Right Stick |
| **Shoot / Accelerate (Gas)** | **Left Mouse Button** *(or `X`)* | Right Trigger (`RT`) |
| **Aim / Brake / Reverse** | **Right Mouse Button** *(or `Z`)* | Left Trigger (`LT`) |
| **Sprint** | `Shift` | `L3` |
| **Walk** | Hold `G` | Left Stick pushed part-way (`walk_scale`, 0.4) |
| **Confirm / Accept** | `Enter` | `A` |
| **Jump / Handbrake** | `Space` | `A` |
| **Crouch / Back** | `Ctrl` / `Backspace` | `B` |
| **Melee** | `B` | `X` |
| **Interact / Enter or Exit Vehicle** | `F` or `E` | `Y` |
| **Weapon / Item Wheel** | Hold `Tab` | Left Bumper (`LB`) |
| **Next Inventory Panel** | Middle click while holding `Tab` | `LB` + `RB` |
| **Take Cover** | `Q` or middle click | Right Bumper (`RB`) |
| **Cycle Weapons / D-Pad Left-Right** | **Mouse Scroll Wheel** | D-Pad Left / Right |
| **Look Behind** | `C` | Right Stick Click (`R3`) |
| **Focus / Special** | `CapsLock` *(default; configurable as `focus` in `controls.ini`)* | Left + Right Stick Click (`LS+RS`) |
| **Phone / D-Pad** | `T` for phone, arrow keys for D-pad | D-Pad Up / Down / Left / Right |
| **Map** | `M` or `V` | View |
| **Pause** | `Esc` or `P` | Menu |
| **Cesium Settings Menu** | **`F10`** | `View` + `Menu` (`Create` + `Options` on PlayStation), or `LB` + `RB` + `View` |
| **First-person view** *(build 1.0.2.1)* | **`F7`** | — |
| **Cesium Performance Overlay** | **`F9`** | — |
| **Borderless Window Toggle** | **`Alt + Enter`** | — |

### Controls profiles
`F10` → Controls starts with a **Controls profile** row. **Classic PC** is the default above and uses the game's **Default** controller scheme. **Modern PC** is the previous built-in layout. Picking a preset replaces the bindings and keeps the mouse options. Editing a binding saves the layout as **Custom**.

Use `profile = classic`, `profile = modern` or `profile = custom` in `controls.ini`. A file with an older or unknown profile name is recognised by its layout: the Classic PC layout loads as Classic PC, anything else as Custom. Existing Classic PC preset files pick up the inventory and puzzle shortcuts automatically. Edited layouts retain their bindings. Some INI names predate the game's Default layout. For example, `sprint` sends Xbox A, `crouch` sends L3, and `reload` sends Xbox B. The table above lists what those buttons do in the game.

In **F10 → Controls**, mouse sensitivity, invert Y, wheel direction and vehicle auto-center remain editable even when their environment variables are set. On startup, each row uses the value in `controls.ini` if present. Otherwise it starts from `CESIUM_MOUSE_SENS`, `CESIUM_MOUSE_INVERT_Y`, `CESIUM_WHEEL_SCROLL_INVERT` or `CESIUM_VEHICLE_AUTO_CENTER`, respectively. Selecting a value saves it in `controls.ini` for the next launch. Mouse and wheel changes take effect immediately. Vehicle auto-center takes effect immediately when its camera hook is active.

### Sharing `F10` settings (export / import)
`F10` → Picture → **Export settings** writes every `F10` setting to `cesium-settings-export.ini` beside `settings.ini` and shows it in Explorer; **Import settings** (same tab; `F10` → Display → Menu in the new look) reads such a file chosen in the Windows file dialog and applies it through the menu's own save. The file has `[cesium-settings]` (`format`, `version = 1`), `[settings]` (the `settings.ini` options), `[menu]` (the menu's own options and start options) and `[controls]` (profile, mouse options, keyboard driving and, for a Custom profile, every binding). Unknown keys are ignored; invalid values are skipped, and the result line says how many were applied, skipped and ignored and whether some wait for the next start. Never exported or imported: folders and paths (`pipeline_cache_dir`, anything `*_dir` / path / DLL / device-like), and the memory budgets (`stream_budget`, `card_budget`), which depend on the machine. An option fixed by an environment variable or the command line is skipped.

### Vehicle Controls
- **Keyboard driving** (on by default in Classic PC, configurable with `keyboard_driving` in `controls.ini`). At the wheel, `W` / `S` are gas / brake, `A` / `D` steer, `Space` is the handbrake, and `Shift` / `Ctrl` lean. In the Cinematic Camera and other non-gameplay vehicle cameras (body / mod shop menus) `Shift` / `Ctrl` keep their normal bindings, so Classic PC `Ctrl` is **B** (back / exit) there.
- **Putting the phone away at the wheel** (`wheel_phone_back`, on by default). The phone's back / put-away prompt is **B**, which Classic PC shows as `Ctrl`, but at the wheel `Ctrl` leans. After you press the phone key (`T` / `Up`) at the wheel, a lean key bound to B (Classic PC: `Ctrl`) sends B instead of leaning until 8 seconds pass without phone input (arrow keys, `Enter`, `Backspace`, `Ctrl`) or you leave the driver's seat. `Backspace` always works too. Set `wheel_phone_back = 0` to keep `Ctrl` a lean key.
- **No vehicle camera auto-center** (`vehicle_auto_center = 0`, or `CESIUM_VEHICLE_AUTO_CENTER=0`): in a vehicle the camera stays where you left it.
- **`F8`** cycles vehicle camera auto-center between `auto`, `off` and `on`, and saves the choice as `vehicle_auto_center` in `controls.ini`. It works only while the auto-center hook is active (build 1.0.2.1).
- **`F5`** switches on-foot keys on and off. While it's on, keyboard driving and the flight keys are off, so in a vehicle your keys do what they do on foot. It isn't saved, so it is always off when the game starts.

- **Horn / radio / headlights** (Classic PC binds `G`, `Q` and `H`). With keyboard driving enabled, these keys sound the horn, open the radio / vehicle menu, and toggle headlights. While the weapon / item wheel key (`Tab`) is held they keep their on-foot action, so `Tab` + `Q` switches the wheel's panel (RB) on a bike or in a car as it does on foot. For NOS in a boost-equipped vehicle, try the horn key (`G` by default in Classic PC). It sends left-stick click (`LS`) at the wheel; rebind `horn` in `controls.ini` to change it.

- **Pilot-seat flight keys** (Classic PC, configurable with the flight bindings in `controls.ini`). Hold `W` to accelerate or climb in a helicopter and `S` to brake or descend. `A` / `D` work the rudder. To take off in a plane, build speed with `W` and keep it held while pulling the nose up with `Num5` or `K`. `Num8` / `I` lower the nose. `Num4` / `J` and `Num6` / `L` roll left and right. `Num+` / `Num-` are alternate throttle keys and `Num7` / `Num9` are alternate rudder keys. `Space` / `Num0` fire and `G` toggles the landing gear. Turn NumLock on to use the numpad. Mouse buttons keep their trigger inputs unless a flight binding claims them. Set `flight_mouse = 1` (or `CESIUM_FLIGHT_MOUSE=1`) to control pitch and roll with the mouse in the pilot seat.

These need build 1.0.2.1 (checked at start) and change nothing when left off.

### Puzzle drag (swipe / drag / turn minigames)
When a puzzle shows the **R** stick icon, hold **R** or **Mouse5** and move the mouse in the indicated direction. You can keep the mouse still to hold the angle, or trace a circle to turn the stick. Release the button to center it.

Classic PC uses **Mouse4** for left-stick puzzles. Both drag bindings are editable in F10 or with `left_stick_drag` and `right_stick_drag`. The camera pauses during a drag. With both held, the mouse moves only the stick whose key was pressed last and the other stays where it was left, so two-stick puzzles such as hotwiring are set one stick at a time. `stick_drag_range` (default 400 mouse counts) sets how far you move the mouse to reach the edge of the stick's range.

### Customizing Keybinds & Sensitivity (`controls.ini`)
`controls.ini` is **optional** (defaults work automatically without creating it). To customize bindings or sensitivity:
1. Copy [`docs/controls.example.ini`](controls.example.ini) into your main **`Cesium\`** folder and rename it to **`controls.ini`** (next to `options.ini`).
2. Edit any key or sensitivity value and restart the game. The four `right_stick_*` bindings can also be changed live in **F10 → Controls**. They act only while the mouse is idle, and only in mouse & keyboard mode (with `CESIUM_CONTROLS=pad` the keyboard stand-in pad keeps `I` `J` `K` `L`).

F10 saves `controls.ini` as UTF-8. It reads UTF-16 files with a byte order mark and converts them to UTF-8 on the first save. Editing a setting or binding preserves an existing UTF-8 byte order mark. **Reset defaults** in the classic menu writes a fresh UTF-8 file without one.

### Showing PC Key-Cap Button Prompts In-Game
With `CESIUM_PROMPTS=auto` (the default) and `CESIUM_CONTROLS=auto`, prompts follow the last device you used: key caps after a key, a mouse click or a deliberate mouse movement; PlayStation symbols after a DualSense/DS4; Xbox prompts after another pad. Prompts already on screen (doors, vehicle and quick-time prompts) switch as soon as you change device. With `CESIUM_CONTROLS=mnk` or `pad`, `auto` is chosen once at start (key caps for `mnk` or when no controller is connected). To force key caps always, set in `Cesium\bin\launch.ps1`:
```powershell
$env:CESIUM_PROMPTS = 'keys'
```

Original exported icon classes follow the live style too, including hint UI that caches a class instead of looking it up again. Consumers that do not execute the UI scripts retain stock Xbox artwork rather than a keyboard-styled snapshot.

---

## 2. PlayStation DualSense / DualSense Edge / DualShock 4

Enhanced `cesium.exe` includes **native HID support** over **both USB and Bluetooth** — no third-party remappers needed!

1. **Close DS4Windows and Steam completely** before launching! Both tools intercept or create virtual Xbox controllers that conflict with native HID polling.
2. Connect your DualSense or DualShock 4 via USB or Bluetooth and launch `series-s.cmd` or `series-x.cmd`.
3. **PlayStation Prompts** (`Cross`, `Circle`, `Square`, `Triangle`, `L1`–`R2`, `Touchpad`) activate **automatically** when `CESIUM_PROMPTS=auto` detects a PlayStation controller.
4. **Full PS5 DualSense Features** activate **automatically** whenever a PlayStation pad is connected — including pads woken from sleep or plugged in **after** `cesium` starts (build `1.0.2.1`; Xbox controllers keep stock Xbox rumble and trigger behavior while no PlayStation pad is connected, and with `CESIUM_CONTROLS=auto`, `CESIUM_PROMPTS=auto` switches to PlayStation prompts once the pad is used):
   - **Adaptive Triggers** (`CESIUM_DS_TRIGGERS=1`, default auto): byte-accurate PS5 trigger effects (`Weapon`, `Feedback`, `MultiFeedback`, `Slope`, `Vibration`, `MultiVibration`) on L2 & R2 over USB and Bluetooth. Active triggers are automatically released (`0x05`) and rumble motors stopped when the game exits so triggers do not stay stiff.
   - **Full press at 95%**: 95% of a DualSense trigger's travel reads as fully pressed, with or without adaptive triggers. The Xbox build expects a full pull in places, and DualSense triggers often stop a few percent short of their end (wear, unit variation, or an adaptive-trigger effect's resistance).
   - **R2 Vehicle Throttle Notch** & **PS5 Rumble Curve**: authentic PS5 70% R2 car throttle bump and PS5 dual-motor rumble split.
   - **Dynamic Light Bar**: follows the title's live PS5 light bar effects (e.g. flashing red/blue police lights) unless overridden via `CESIUM_DS_LIGHTBAR`.
   - **USB Audio Haptics (`PadHaptics`)** (`CESIUM_DS_HAPTICS=1`, default auto): streams the title's `PadHaptics` submix to channels 3–4 (the actuators) of the 4-channel USB DualSense audio endpoint when connected over USB. Channels 1–2 are zeroed, so the **DualSense built-in speaker stays silent**.
   - **Capacitive Touchpad** (`CESIUM_DS_TOUCHPAD`, default `auto`/`on`, USB and Bluetooth): on the world map (build `1.0.2.1`), **1-finger drag** pans the map and **2-finger pinch** zooms smoothly around the center reticle; during gameplay, deliberate **4-direction 1-finger swipes** emit D-pad taps (up/down/left/right) with deadzone and duration filtering to ignore accidental thumb brushes. Set `CESIUM_DS_TOUCHPAD=map` for map pan/pinch only, `split` to also split right-half clicks to `Menu` (left half stays `View`), or `0`/`off` to disable capacitive gestures (physical click stays `View`).
   - **Not with `SDL3.dll`:** the trigger effects and the light bar are sent by cesium's own HID reader, which only runs while pads are read through XInput. If `SDL3.dll` is in `Cesium\bin\` (or in the folder `CESIUM_SDL_PATH` names) and starts, SDL becomes the pad source and reads the gamepads it recognizes, a DualSense included, and cesium's HID reader is not started, so the triggers and light bar get nothing from the game. `play.log` tells which path is active: `host pads: from SDL <version> (<path>)` means SDL, while `PlayStation pad connected` and `PlayStation pad active: ...` mean the HID reader. To get them, remove or rename `SDL3.dll`, or point `$env:CESIUM_SDL_PATH` in `launch.ps1` at an empty folder. See #1083 for reading PlayStation pads over HID even with SDL present.
5. **Optional Customization** (live in **`F10 → Controls → Pad`**, or via `Cesium\bin\launch.ps1`):
   - **DualSense trigger intensity** (`CESIUM_DS_TRIGGER_STRENGTH`): scale adaptive trigger strength live between `Strong` (default), `Medium`, `Weak`, or `Off`
   - **DualSense light bar** (`CESIUM_DS_LIGHTBAR`): switch live between `Dynamic (game)`, `Off`, `Blue`, `Red`, `Amber`, `Magenta`, `White` (or set any `#RRGGBB` hex color in env)
   - **DualSense USB haptics & gain** (`CESIUM_DS_HAPTICS`, `CESIUM_HAPTICS_GAIN_DB`): toggle USB actuator haptics and adjust gain (`0` to `+14 dB`, default `+8 dB`) live in `F10 → Controls`
   - `$env:CESIUM_DS_TRIGGER_RUMBLE = 'wall'` (use rigid wall instead of 28–80 Hz vibration for scalar trigger rumble fallback)
   - `$env:CESIUM_PROMPTS = 'xbox'` (if you prefer Xbox ABXY icons on a PlayStation pad)

---

## 3. Other Controllers via SDL3 (Switch Pro, 8BitDo, Generic Bluetooth/USB Pads)

Without extra files, `cesium.exe` reads pads through **XInput**, which only sees Xbox controllers (and pads that pretend to be one). A Nintendo Switch Pro Controller, 8BitDo pads in Switch/Android mode, or a generic Bluetooth gamepad can work everywhere else in Windows and still do nothing in the game.

`cesium.exe` can read those through **SDL3**'s gamepad API. It loads `SDL3.dll` at startup if the file is there; the package does not ship it.

1. Download the official Windows build from the [SDL releases](https://github.com/libsdl-org/SDL/releases): `SDL3-<version>-win32-x64.zip` (cesium is built against SDL 3.4's headers; take a 3.4.x or newer release).
2. Extract **`SDL3.dll`** only, into **`Cesium\bin\`** (next to `cesium.exe`). To keep it somewhere else, set `$env:CESIUM_SDL_PATH` in `Cesium\bin\launch.ps1` to that folder.
3. Start the game as usual. `Cesium\logs\play.log` says which reader is in use:
   - without the DLL: `host pads: from XInput, and DualShock 4 / DualSense over HID: SDL3.dll not loaded from …` (with `CESIUM_DUALSENSE=0`: `host pads: from XInput only …`)
   - with it, when a pad connects: `host pads: connected: <pad name>`
4. As with the DualSense, close Steam (Steam Input) and remappers such as DS4Windows / BetterJoy, so the pad isn't seen twice.

Notes:
- **Button prompts follow the last device used** with `CESIUM_CONTROLS=auto`. A pad read through SDL cannot say it is a PlayStation pad, so it gets Xbox prompts unless a PlayStation pad was seen over HID at start; force the style you want in `launch.ps1`: `$env:CESIUM_PROMPTS = 'playstation'`. With `CESIUM_CONTROLS=mnk` or `pad`, prompts are chosen once at start.
- **Input starts once pipeline compilation reaches 100 %**, the same as for any pad.
- **A DualSense read by SDL gets no adaptive triggers or light bar effects** (see section 2). Leave `SDL3.dll` out if you only play with a PlayStation pad.

### Steam Controller (2026 / Gen 2) on Windows

If Steam's desktop layout sends keyboard or mouse input, you can use the controller directly through SDL for the sticks, d-pad and face buttons. Exit Steam, install the Windows x64 SDL3 DLL as described above, connect the controller and start your usual Series S or Series X launcher. SDL 3.4.22 was tested with the wireless puck.

In `Cesium\logs\play.log`, `host pads: from SDL` identifies the SDL version and DLL path, and `host pads: connected: <pad name>` confirms CESIUM opened the controller. The messages can appear in either order.

### Nintendo Switch Pro and paired Joy-Con prompts

With **Controls** and **Button icons** both set to **Auto**, using an SDL-recognized Switch Pro or combined Joy-Con (L/R) selects Nintendo prompts. The style takes effect on first input from that controller. Face labels follow physical positions: Xbox A/B/X/Y become Nintendo B/A/Y/X, LB/RB become L/R, LT/RT become ZL/ZR, and Menu/View become +/−. Input bindings are unchanged. Prompts already on screen, including cached hints, use main's existing live selector. Keyboard/mouse or another controller selects its corresponding style again.

Pair both original Switch Joy-Cons with Windows over Bluetooth. SDL's default HIDAPI settings combine them into one **Nintendo Switch Joy-Con (L/R)** controller. Individual Joy-Cons have different layouts and are not automatically assigned this style. Family travels with each input snapshot, so a replacement controller cannot inherit a disconnected Nintendo pad's identity.

Choose **Nintendo** in **Button icons**, or set `CESIUM_PROMPTS=nintendo` (aliases `switch`, `switch-pro`), for a fixed style at the next launch. This also works when a receiver or streaming application presents the controller as Xbox and hides its Nintendo identity. Automatic detection needs SDL3.dll; no additional controller driver is introduced here.

Labels assume positional input mapping. A custom SDL mapping that swaps the face buttons to match their printed letters should instead use Xbox prompts (`CESIUM_PROMPTS=xbox`).

### Nintendo Layout: Buttons by Printed Letter Instead of Position

SDL reports face buttons **by position**: the bottom button is Xbox **A**, which on a Nintendo pad is printed **B**. So when the game shows "A", you press the button labelled B (and X/Y are swapped the same way). The shoulders, triggers, `+`/`−` and stick clicks already line up (L/R = LB/RB, ZL/ZR = LT/RT, `+` = Menu, `−` = View).

To have the printed letters match the on-screen Xbox letters instead, give SDL a mapping with A↔B and X↔Y swapped. SDL reads `SDL_GAMECONTROLLERCONFIG` from the environment when it starts, and `launch.ps1` only clears `CESIUM_*` variables, so add this line to `Cesium\bin\launch.ps1` next to the other `$env:` lines. It covers the **Nintendo Switch Pro Controller** over Bluetooth (`0500…`) and USB (`0300…`):

```powershell
$env:SDL_GAMECONTROLLERCONFIG = "0500b7e67e0500000920000000006803,Nintendo Switch Pro Controller,a:b1,b:b0,back:b4,dpdown:h0.4,dpleft:h0.8,dpright:h0.2,dpup:h0.1,guide:b5,leftshoulder:b9,leftstick:b7,lefttrigger:a4,leftx:a0,lefty:a1,rightshoulder:b10,rightstick:b8,righttrigger:a5,rightx:a2,righty:a3,start:b6,x:b3,y:b2,misc1:b11,`n0300b7e67e0500000920000000006803,Nintendo Switch Pro Controller,a:b1,b:b0,back:b4,dpdown:h0.4,dpleft:h0.8,dpright:h0.2,dpup:h0.1,guide:b5,leftshoulder:b9,leftstick:b7,lefttrigger:a4,leftx:a0,lefty:a1,rightshoulder:b10,rightstick:b8,righttrigger:a5,rightx:a2,righty:a3,start:b6,x:b3,y:b2,misc1:b11,"
```

- The mapping is SDL's own default for this pad with only `a`/`b` and `x`/`y` exchanged; `` `n `` separates the two lines.
- Other pads have their own GUID (the first field). Take that pad's default SDL mapping and swap the same four entries.
- Remove the line to go back to positional buttons. It is read only at startup.
- Updating cesium replaces `launch.ps1`, so add the line again after an update.

---

## 4. Native `mods\` Loader

`cesium.exe` loads `.dll` and `.asi` plugins natively at startup with no `xinput1_4.dll` proxy needed:

1. Create a **`mods`** folder inside your `Cesium\` folder (`Cesium\mods\`).
2. Drop your `.dll` or `.asi` plugin files into `Cesium\mods\`.
   - **ASI plugin hosts (`CESIUM_ASI_HOSTS`):** If you use a DLL plugin host that loads `.asi` files from its own folder itself, list its filename in `CESIUM_ASI_HOSTS` (comma- or semicolon-separated, for example `CESIUM_ASI_HOSTS=PluginHost.dll`). Once that host DLL loads, cesium leaves `.asi` files in the same folder for it instead of loading them twice. If the host DLL fails to load, cesium loads those `.asi` files itself.
3. **Overlay Controller Hold (`CESIUM_TRAINER=1`):** When `CESIUM_TRAINER=1` is set, `cesium.exe` maps a shared controller-hold page (`0x5A52_4F58_0000`) so external overlay menus can pause in-game D-Pad / A / B / LB / RB inputs while open.
4. Set `$env:CESIUM_NO_MODS = '1'` to boot with all mods disabled.

### Sharing mods on Linux / Proton

CESIUM also searches `%LOCALAPPDATA%\cesium\mods` after `<cesium-root>\mods` and `<exe-dir>\mods`. Builds started with the Linux release's `linux/run.sh` use the same Wine/Proton prefix by default (`~/.local/share/cesium/pfx`), so they already share this folder. Run `linux/run.sh --print-env` to see the actual `WINEPREFIX`.

For separate prefixes, such as those for different Steam shortcuts, link each prefix's mods folder to the same Linux directory. With the game stopped, set `shared` to your existing mods directory and `prefix` to the prefix used to launch CESIUM. This example requires GNU coreutils for `ln -sT`:

```bash
shared="/absolute/path/to/shared-mods"
prefix="/absolute/path/to/prefix"  # Steam compatdata's pfx directory, if using Steam
local="$prefix/drive_c/users/steamuser/AppData/Local/cesium"
mkdir -p "$local"
ln -sT "$shared" "$local/mods"
```

Repeat for each prefix. `steamuser` is common in Proton; use the actual Windows user and `%LOCALAPPDATA%` path for your prefix if different. If `mods` already exists, preserve or move its contents before creating the link; the command fails rather than replacing an existing directory or link. All linked prefixes can load the same DLLs and ASIs, so only share mods you trust. `CESIUM_NO_MODS=1` disables CESIUM's directory-based mod loading.

The Proton container must be able to access the link's target. Keep the shared directory under your home directory if possible. If it is outside the directories the container can see, add its path to `PRESSURE_VESSEL_FILESYSTEMS_RW`. For example, to launch `linux/run.sh` while preserving any existing entries:

```bash
PRESSURE_VESSEL_FILESYSTEMS_RW="${PRESSURE_VESSEL_FILESYSTEMS_RW:+$PRESSURE_VESSEL_FILESYSTEMS_RW:}$shared" linux/run.sh
```
