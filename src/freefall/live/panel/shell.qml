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

    LiveStatus { id: status }

    property bool closing: false
    property bool editing: false
    property string failure: ""
    property string lastError: ""
    readonly property color ink: "#eef4ff"
    readonly property color muted: "#a6afbf"
    readonly property color accent: "#68e4ca"

    function submit(text: string): void {
        if (!text.trim() || !status.ready) return;
        root.editing = false;
        entry.clear();
        status.lastRequest = text.trim();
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
        try {
            status.receive(JSON.parse(line));
        } catch (e) {
            status.rejection = "Could not read Live feedback";
        }
    }

    Timer {
        id: deadline
        interval: 4500
        onTriggered: Qt.quit()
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
            status.ready = status.microphone = status.listening = status.busy = root.editing = false;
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
        implicitWidth: root.editing || response.visible || rejection.visible || prompt.visible || status.lastAction || status.heard ? 480 : 336
        implicitHeight: content.implicitHeight + 24

        ColumnLayout {
            id: content
            width: parent.width - 8
            x: 4
            y: 4
            spacing: 6

            Rectangle {
                id: rejection
                visible: status.rejection !== "" && !root.failure
                Layout.fillWidth: true
                implicitHeight: Math.max(46, reason.implicitHeight + 20)
                radius: 16
                color: "#fc301f25"
                border.color: "#8a4c46"

                Text {
                    id: reason
                    x: 16
                    width: parent.width - 64
                    anchors.verticalCenter: parent.verticalCenter
                    text: status.rejection
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    maximumLineCount: 5
                    elide: Text.ElideRight
                    font.pixelSize: 14
                    color: "#ffb8a7"
                }
                Action {
                    anchors.right: parent.right
                    anchors.rightMargin: 6
                    anchors.verticalCenter: parent.verticalCenter
                    symbol: "close"
                    hint: "Dismiss error"
                    onClicked: status.rejection = ""
                }
            }

            Rectangle {
                id: response
                visible: status.reply !== "" || root.failure !== ""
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
                        text: root.failure || status.reply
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
                    visible: !root.failure && !status.busy
                    onClicked: {
                        message.selectAll();
                        message.copy();
                        message.deselect();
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
                        else status.reply = "";
                    }
                }
            }

            Rectangle {
                id: prompt
                visible: !!status.confirmation && status.ready
                Layout.fillWidth: true
                implicitHeight: Math.max(56, question.implicitHeight + 20)
                radius: 16
                color: "#fc1b2b30"
                border.color: root.accent

                Text {
                    id: question
                    x: 16
                    width: parent.width - 112
                    anchors.verticalCenter: parent.verticalCenter
                    text: status.confirmation ? status.confirmation.summary : ""
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    font.pixelSize: 14
                    color: root.ink
                }
                Row {
                    anchors.right: parent.right
                    anchors.rightMargin: 8
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 6
                    Action {
                        symbol: "close"
                        hint: "Deny"
                        tint: "#ffb8a7"
                        onClicked: worker.write(status.answer(false))
                    }
                    Action {
                        symbol: "check"
                        hint: "Approve"
                        tint: root.accent
                        onClicked: worker.write(status.answer(true))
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
                                        running: !root.failure && (!status.ready || status.busy || status.listening)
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
                                text: root.failure ? "Live unavailable" : !status.ready ? "Starting locally" : status.activity
                                font.pixelSize: 15
                                font.weight: Font.DemiBold
                                color: root.ink
                            }
                            Text {
                                width: parent.width
                                text: status.subtitle
                                textFormat: Text.PlainText
                                maximumLineCount: 1
                                elide: Text.ElideRight
                                font.pixelSize: 12
                                color: status.heard || status.lastAction ? root.accent : root.muted
                            }
                        }
                        MouseArea {
                            anchors.fill: parent
                            enabled: !root.editing && status.ready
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
                        symbol: status.microphone ? "mic" : "mic_off"
                        hint: status.microphone ? "Mute microphone" : "Enable microphone"
                        enabled: status.ready
                        tint: status.microphone ? root.accent : root.muted
                        onClicked: worker.write(status.microphone ? "/mic off\n" : "/mic on\n")
                    }
                    Action {
                        symbol: "stop_circle"
                        hint: "Stop current action"
                        enabled: status.ready
                        tint: "#ffb8a7"
                        onClicked: worker.write("/stop\n")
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
