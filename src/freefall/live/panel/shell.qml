pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Quickshell
import Quickshell.Io
import Quickshell.Wayland

ShellRoot {
    id: root
    settings.watchFiles: false

    property bool ready: false
    property bool closing: false
    property bool drive: false
    property bool microphone: false
    property bool listening: false
    property bool busy: false
    property bool editing: false
    property string failure: ""
    property string lastError: ""
    property string reply: ""
    property string lastRequest: ""
    property string lastAction: ""
    readonly property color ink: "#eef4ff"
    readonly property color muted: "#a6afbf"
    readonly property color accent: "#68e4ca"

    function submit(text: string): void {
        if (!text.trim() || !root.ready) return;
        root.editing = false;
        entry.clear();
        root.reply = "";
        root.lastRequest = text.trim();
        worker.write(text.trim() + "\n");
    }

    function finish(): void {
        root.editing = false;
        root.closing = true;
        if (!worker.running) {
            Qt.quit();
        } else {
            worker.write("/quit\n");
            deadline.start();
        }
    }

    function receive(line: string): void {
        if (!line.trim()) return;
        let data;
        try {
            data = JSON.parse(line);
        } catch (e) {
            return;
        }
        switch (data.event) {
        case "live":
            root.drive = data.mode === "drive";
            root.microphone = data.mic;
            root.ready = true;
            break;
        case "mic":
            root.microphone = data.active;
            root.listening = false;
            break;
        case "activity":
            if (data.data.who === "agent") {
                root.busy = data.data.active;
                if (data.data.interrupted || root.busy) root.reply = "";
                if (data.data.interrupted) {
                    root.lastAction = "";
                    clearAction.stop();
                }
            } else {
                root.listening = data.data.active;
                if (root.listening) {
                    root.reply = "";
                    root.lastAction = "";
                    clearAction.stop();
                }
            }
            break;
        case "omni_action":
            if (data.call) {
                root.lastAction = data.call;
                clearAction.restart();
            }
            break;
        case "user":
            root.lastRequest = data.text;
            break;
        case "partial":
        case "agent":
            root.reply = data.text;
            break;
        case "action":
            if (!data.result.ok) root.reply = data.result.error || "Action failed";
            else if (!root.drive) root.reply = "Preview · " + data.result.observed.planned.join(", ");
            else if (root.lastAction) clearAction.restart();
        }
        if (!root.busy && root.reply && root.reply.length < 85 && !root.reply.startsWith("Dictating")) hide.restart();
        else hide.stop();
    }

    Timer {
        id: clearAction
        interval: 4000
        onTriggered: root.lastAction = ""
    }

    Timer {
        id: deadline
        interval: 4500
        onTriggered: Qt.quit()
    }
    Timer {
        id: hide
        interval: 14000
        onTriggered: root.reply = ""
    }
    Process {
        id: worker
        command: JSON.parse(Quickshell.env("FREEFALL_LIVE_WORKER") || "[]")
        running: true
        stdinEnabled: true
        stdout: SplitParser {
            onRead: line => root.receive(line)
        }
        stderr: SplitParser {
            onRead: line => root.lastError = line.slice(0, 240)
        }
        onExited: (exitCode, exitStatus) => {
            if (root.closing || exitCode === 0) {
                Qt.quit();
                return;
            }
            root.ready = root.microphone = root.busy = root.editing = false;
            root.failure = root.lastError || "Live stopped unexpectedly";
        }
    }

    component Action: AbstractButton {
        id: button
        required property string symbol
        required property string hint
        property color tint: root.ink
        implicitWidth: 34
        implicitHeight: 34
        focusPolicy: Qt.NoFocus
        Accessible.name: hint
        ToolTip.visible: hovered
        ToolTip.delay: 450
        ToolTip.text: hint
        background: Rectangle {
            radius: height / 2
            color: button.down ? "#465062" : button.hovered ? "#333b4a" : "transparent"
        }
        contentItem: Text {
            text: button.symbol
            color: button.tint
            opacity: button.enabled ? 1 : .35
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
            font.family: "Material Symbols Rounded"
            font.pixelSize: 21
        }
    }

    PanelWindow {
        id: panel
        screen: Quickshell.screens.reduce((a, b) => a.width > b.width ? a : b)
        color: "transparent"
        anchors.bottom: true
        WlrLayershell.namespace: "freefall-live"
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.exclusionMode: ExclusionMode.Ignore
        WlrLayershell.keyboardFocus: root.editing ? WlrKeyboardFocus.Exclusive : WlrKeyboardFocus.None
        implicitWidth: root.editing || response.visible ? 480 : 336
        implicitHeight: content.implicitHeight + 24

        ColumnLayout {
            id: content
            width: parent.width - 8
            x: 4
            y: 4
            spacing: 6

            Rectangle {
                id: response
                visible: root.reply !== "" || root.failure !== ""
                Layout.fillWidth: true
                implicitHeight: Math.max(72, Math.min(290, message.contentHeight + 28))
                radius: 20
                color: "#fc161c27"
                border.color: "#3d4759"
                Flickable {
                    id: scroll
                    x: 18
                    y: 14
                    width: parent.width - 66
                    height: parent.height - 28
                    contentHeight: message.contentHeight
                    contentWidth: width
                    boundsBehavior: Flickable.StopAtBounds
                    clip: true
                    ScrollBar.vertical: ScrollBar {}
                    TextEdit {
                        id: message
                        width: scroll.width - 8
                        text: root.failure || root.reply
                        textFormat: TextEdit.PlainText
                        font.pixelSize: 15
                        font.weight: Font.Medium
                        color: root.failure ? "#ffb8a7" : root.ink
                        wrapMode: TextEdit.Wrap
                        readOnly: true
                        selectByMouse: true
                        selectionColor: "#3a635d"
                        onTextChanged: scroll.contentY = 0
                    }
                }
                Action {
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    anchors.margins: 4
                    symbol: "content_copy"
                    hint: "Copy response"
                    tint: root.muted
                    visible: !root.failure && !root.busy
                    onClicked: {
                        message.selectAll();
                        message.copy();
                        message.deselect();
                        hide.stop();
                    }
                }
                Action {
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 6
                    symbol: "close"
                    hint: "Dismiss"
                    tint: root.muted
                    onClicked: {
                        if (root.failure) root.finish();
                        else root.reply = "";
                    }
                }
            }

            Rectangle {
                Layout.fillWidth: true
                implicitHeight: 58
                radius: 29
                color: "#fc101620"
                border.color: root.editing ? root.accent : "#455165"
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 15
                    anchors.rightMargin: 10
                    spacing: 4

                    Item {
                        implicitWidth: 34
                        implicitHeight: 34
                        Row {
                            anchors.centerIn: parent
                            spacing: 3
                            Repeater {
                                model: 4
                                Rectangle {
                                    id: bar
                                    required property int index
                                    width: 4
                                    height: [10, 22, 16, 8][index]
                                    radius: 2
                                    anchors.verticalCenter: parent.verticalCenter
                                    color: index < 2 ? root.accent : "#92b8ff"
                                    SequentialAnimation on scale {
                                        running: !root.failure && (!root.ready || root.busy || root.listening)
                                        loops: Animation.Infinite
                                        NumberAnimation { to: .6; duration: 170 + 30 * bar.index }
                                        NumberAnimation { to: 1; duration: 250 - 30 * bar.index }
                                        onRunningChanged: if (!running) bar.scale = 1
                                    }
                                }
                            }
                        }
                    }

                    Item {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.leftMargin: 5
                        Column {
                            width: parent.width
                            anchors.verticalCenter: parent.verticalCenter
                            visible: !root.editing
                            spacing: 1
                            Text {
                                text: root.failure ? "Live unavailable" : !root.ready ? "Starting locally" : root.listening ? "Listening" : root.busy ? "Working" : "Freefall"
                                font.pixelSize: 15
                                font.weight: Font.DemiBold
                                color: root.ink
                            }
                            Text {
                                width: parent.width
                                text: root.lastAction ? root.lastAction : root.busy && root.lastRequest ? root.lastRequest : root.ready ? (root.drive ? "Drive" : "Preview") + "  ·  " + (root.microphone ? "Mic on" : "Click to type") : "Local Omni"
                                textFormat: Text.PlainText
                                elide: Text.ElideRight
                                font.pixelSize: 12
                                color: root.lastAction ? root.accent : root.muted
                            }
                        }
                        MouseArea {
                            anchors.fill: parent
                            enabled: !root.editing && root.ready
                            cursorShape: Qt.IBeamCursor
                            onClicked: {
                                root.editing = true;
                                entry.forceActiveFocus();
                            }
                        }
                        TextField {
                            id: entry
                            anchors.fill: parent
                            visible: root.editing
                            maximumLength: 2000
                            color: root.ink
                            selectionColor: "#3a635d"
                            font.pixelSize: 15
                            selectByMouse: true
                            placeholderTextColor: root.muted
                            placeholderText: "Ask Freefall…"
                            background: null
                            onAccepted: root.submit(text)
                            Keys.onEscapePressed: {
                                entry.clear();
                                root.editing = false;
                            }
                        }
                    }
                    Action {
                        visible: root.editing
                        symbol: "arrow_upward"
                        hint: "Send"
                        tint: root.accent
                        onClicked: root.submit(entry.text)
                    }
                    Action {
                        symbol: root.microphone ? "mic" : "mic_off"
                        hint: root.microphone ? "Mute microphone" : "Enable microphone"
                        enabled: root.ready
                        tint: root.microphone ? root.accent : root.muted
                        onClicked: worker.write(root.microphone ? "/mic off\n" : "/mic on\n")
                    }
                    Action {
                        symbol: "stop_circle"
                        hint: "Stop current action"
                        enabled: root.ready
                        tint: "#ffb8a7"
                        onClicked: {
                            root.reply = "";
                            worker.write("/stop\n");
                        }
                    }
                    Action {
                        symbol: "close"
                        hint: "End Live"
                        tint: root.muted
                        onClicked: root.finish()
                    }
                }
            }
        }
    }
}
