import QtQml

QtObject {
    id: status

    property bool ready: false
    property bool drive: false
    property bool microphone: false
    property bool listening: false
    property bool busy: false
    property string reply: ""
    property string rejection: ""
    property var confirmation: null
    property string lastRequest: ""
    property string lastAction: ""
    property bool heard: false
    readonly property string activity: listening ? (busy ? "Listening · Working" : "Listening") : confirmation ? "Waiting for you" : busy ? "Working" : "Freefall"
    readonly property string subtitle: heard && microphone ? lastRequest
        : lastAction || (busy && lastRequest ? lastRequest
        : ready ? (drive ? "Drive" : "Preview") + "  ·  " + (microphone ? "Mic on" : "Click to type") : "Local Omni")

    function answer(approved: bool): string {
        if (!confirmation) return "";
        const id = confirmation.confirm_id;
        confirmation = null;
        return (approved ? "/approve " : "/deny ") + id + "\n";
    }

    function receive(data: var): void {
        switch (data.event) {
        case "live":
            drive = data.mode === "drive";
            microphone = data.mic;
            listening = false;
            heard = false;
            ready = true;
            break;
        case "mic":
            microphone = data.active;
            listening = false;
            heard = false;
            break;
        case "confirmation":
            confirmation = data.request;
            break;
        case "activity":
            if (data.data.who === "agent") {
                busy = data.data.active;
                if (data.data.interrupted) {
                    heard = false;
                    lastAction = "Stopped";
                }
            } else if (data.data.who === "user") {
                if (!listening || !data.data.active) heard = false;
                listening = microphone && data.data.active;
            }
            break;
        case "omni_action":
            heard = false;
            rejection = "";
            if (data.call !== "say") reply = "";
            lastAction = (drive ? "" : "Preview · ") + data.call;
            break;
        case "omni_result":
            if (!listening) heard = false;
            if (data.ok) {
                rejection = "";
                lastAction = (drive ? "Done · " : "Preview · ") + data.call;
            } else {
                lastAction = "Failed · " + data.call;
                rejection = data.error || "Action failed";
            }
            break;
        case "rejected":
            heard = false;
            reply = "";
            lastAction = "Rejected";
            rejection = data.error || "Action rejected";
            break;
        case "user":
            if (microphone && data.text && data.text.trim()) {
                lastRequest = data.text.trim();
                heard = true;
            }
            break;
        case "partial":
        case "agent":
            if (data.text) {
                heard = false;
                rejection = "";
                lastAction = "say";
                reply = data.text;
            }
            break;
        case "action":
            if (!data.result.ok) {
                rejection = data.result.error || "Action failed";
            } else {
                rejection = "";
                if (!drive) {
                    const observed = data.result.observed || {};
                    lastAction = "Preview · " + (observed.planned || [observed.via || "action"]).join(", ");
                }
            }
            break;
        }
    }
}
