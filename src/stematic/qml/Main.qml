import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Window

ApplicationWindow {
    id: window
    width: 1080
    height: 720
    minimumWidth: 840
    minimumHeight: 600
    visible: true
    title: "Stematic"
    color: canvasColor

    readonly property color canvasColor: "#0C0C0D"
    readonly property color surface: "#111214"
    readonly property color surfaceRaised: "#17181B"
    readonly property color surfaceHover: "#1C1D21"
    readonly property color borderColor: "#292A2F"
    readonly property color borderStrongColor: "#3A3B42"
    readonly property color textPrimary: "#F4F4F5"
    readonly property color textSecondary: "#A1A1AA"
    readonly property color textTertiary: "#71717A"
    readonly property color controlDisabled: "#27282D"
    readonly property color focusRing: "#D4D4D8"
    readonly property int renderedResultCount: resultList.count

    component AppIcon: Image {
        property int iconSize: 18
        sourceSize.width: iconSize
        sourceSize.height: iconSize
        width: iconSize
        height: iconSize
        fillMode: Image.PreserveAspectFit
        smooth: true
    }

    component IconButton: Button {
        id: button
        property url iconSource
        property string tooltip
        implicitWidth: 36
        implicitHeight: 36
        padding: 0

        ToolTip.visible: hovered && tooltip.length > 0
        ToolTip.text: tooltip
        ToolTip.delay: 450

        contentItem: AppIcon {
            anchors.centerIn: parent
            source: button.iconSource
            iconSize: 17
            opacity: button.enabled ? 1 : 0.35
        }

        background: Rectangle {
            radius: 7
            color: button.down ? window.borderColor : (button.hovered ? window.surfaceHover : "transparent")
            border.color: button.hovered ? window.borderColor : "transparent"
        }
    }

    component SecondaryButton: Button {
        id: button
        property url iconSource
        implicitHeight: 38
        leftPadding: 14
        rightPadding: 14
        font.pixelSize: 13
        font.weight: Font.Medium

        contentItem: Row {
            spacing: 8
            anchors.centerIn: parent
            AppIcon {
                visible: button.iconSource.toString().length > 0
                source: button.iconSource
                iconSize: 16
                opacity: button.enabled ? 1 : 0.35
            }
            Text {
                text: button.text
                color: button.enabled ? window.textPrimary : window.textTertiary
                font: button.font
                anchors.verticalCenter: parent.verticalCenter
            }
        }

        background: Rectangle {
            radius: 7
            color: button.down ? window.borderColor : (button.hovered ? window.surfaceHover : window.surfaceRaised)
            border.color: button.hovered ? window.borderStrongColor : window.borderColor
        }
    }

    component PrimaryButton: Button {
        id: button
        property url iconSource
        implicitHeight: 40
        leftPadding: 17
        rightPadding: 17
        font.pixelSize: 13
        font.weight: Font.DemiBold

        contentItem: Row {
            spacing: 8
            anchors.centerIn: parent
            AppIcon {
                visible: button.iconSource.toString().length > 0
                source: button.iconSource
                iconSize: 16
                opacity: button.enabled ? 1 : 0.3
            }
            Text {
                text: button.text
                color: button.enabled ? "#111214" : window.textTertiary
                font: button.font
                anchors.verticalCenter: parent.verticalCenter
            }
        }

        background: Rectangle {
            radius: 7
            color: button.enabled
                ? (button.down ? "#D4D4D8" : (button.hovered ? "#E4E4E7" : window.textPrimary))
                : window.controlDisabled
            border.color: button.enabled ? "#FFFFFF" : window.borderColor
        }
    }

    component SectionLabel: Text {
        color: window.textTertiary
        font.pixelSize: 11
        font.weight: Font.DemiBold
        font.letterSpacing: 0.7
    }

    component Divider: Rectangle {
        color: window.borderColor
        implicitHeight: 1
    }

    header: Rectangle {
        implicitHeight: 54
        color: window.surface

        Rectangle {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            height: 1
            color: window.borderColor
        }

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 18
            anchors.rightMargin: 18
            spacing: 10

            Image {
                source: "../assets/branding/stematic.svg"
                sourceSize.width: 28
                sourceSize.height: 28
                Layout.preferredWidth: 28
                Layout.preferredHeight: 28
            }

            Text {
                text: "Stematic"
                color: window.textPrimary
                font.pixelSize: 14
                font.weight: Font.DemiBold
            }

            Item { Layout.fillWidth: true }

            Text {
                text: controller.busy ? "Processing" : "Ready"
                color: window.textTertiary
                font.pixelSize: 12
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.leftMargin: 24
        anchors.rightMargin: 24
        anchors.topMargin: 22
        anchors.bottomMargin: 20
        spacing: 18

        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4

            Text {
                text: "New separation"
                color: window.textPrimary
                font.pixelSize: 22
                font.weight: Font.DemiBold
            }

            Text {
                text: "Choose a track and where its stems should be saved."
                color: window.textSecondary
                font.pixelSize: 13
            }
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 16

            Rectangle {
                id: sourcePanel
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumWidth: 430
                radius: 10
                color: dropArea.containsDrag || sourceMouse.containsMouse
                    ? window.surfaceRaised
                    : window.surface
                border.width: dropArea.containsDrag ? 2 : 1
                border.color: dropArea.containsDrag ? window.focusRing : window.borderColor

                Behavior on color { ColorAnimation { duration: 100 } }
                Behavior on border.color { ColorAnimation { duration: 100 } }

                DropArea {
                    id: dropArea
                    anchors.fill: parent
                    enabled: !controller.busy
                    onDropped: function(drop) {
                        if (drop.hasUrls && drop.urls.length > 0)
                            controller.setDroppedFile(drop.urls[0])
                    }
                }

                MouseArea {
                    id: sourceMouse
                    anchors.fill: parent
                    hoverEnabled: true
                    enabled: !controller.busy
                    cursorShape: Qt.PointingHandCursor
                    onClicked: controller.chooseAudio()
                }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 22
                    spacing: 0

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        SectionLabel { text: "SOURCE AUDIO" }
                        Item { Layout.fillWidth: true }
                        Text {
                            visible: controller.inputPath.length > 0
                            text: "Selected"
                            color: window.textTertiary
                            font.pixelSize: 11
                        }
                    }

                    Item { Layout.fillHeight: true }

                    Rectangle {
                        Layout.alignment: Qt.AlignHCenter
                        Layout.preferredWidth: 52
                        Layout.preferredHeight: 52
                        radius: 12
                        color: window.surfaceRaised
                        border.color: window.borderColor

                        AppIcon {
                            anchors.centerIn: parent
                            source: controller.inputPath.length > 0 ? "file-audio.svg" : "upload.svg"
                            iconSize: 23
                        }
                    }

                    Item { Layout.preferredHeight: 16 }

                    Text {
                        Layout.fillWidth: true
                        text: controller.inputPath.length > 0 ? controller.inputName : "Drop an audio file here"
                        color: window.textPrimary
                        font.pixelSize: 16
                        font.weight: Font.DemiBold
                        horizontalAlignment: Text.AlignHCenter
                        elide: Text.ElideMiddle
                    }

                    Item { Layout.preferredHeight: 6 }

                    Text {
                        Layout.fillWidth: true
                        text: controller.inputPath.length > 0
                            ? "Click anywhere to choose a different file"
                            : "WAV, MP3, FLAC, M4A, AAC, OGG, OPUS, WMA or AIFF"
                        color: window.textSecondary
                        font.pixelSize: 12
                        horizontalAlignment: Text.AlignHCenter
                    }

                    Item { Layout.preferredHeight: 18 }

                    SecondaryButton {
                        Layout.alignment: Qt.AlignHCenter
                        text: controller.inputPath.length > 0 ? "Replace source" : "Browse audio"
                        iconSource: "folder.svg"
                        enabled: !controller.busy
                        onClicked: controller.chooseAudio()
                    }

                    Item { Layout.fillHeight: true }
                }
            }

            ColumnLayout {
                Layout.preferredWidth: 320
                Layout.minimumWidth: 290
                Layout.maximumWidth: 350
                Layout.fillHeight: true
                spacing: 12

                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: settingsColumn.implicitHeight + 36
                    radius: 10
                    color: window.surface
                    border.color: window.borderColor

                    ColumnLayout {
                        id: settingsColumn
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.leftMargin: 18
                        anchors.rightMargin: 18
                        spacing: 14

                        SectionLabel { text: "SEPARATION" }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 10
                            Text {
                                text: "Model"
                                color: window.textSecondary
                                font.pixelSize: 12
                            }
                            Item { Layout.fillWidth: true }
                            Text {
                                text: controller.modelLabels[controller.modelIndex]
                                color: window.textPrimary
                                font.pixelSize: 12
                                font.weight: Font.Medium
                            }
                        }

                        Divider { Layout.fillWidth: true }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 10
                            Text {
                                text: "Format"
                                color: window.textSecondary
                                font.pixelSize: 12
                            }
                            Item { Layout.fillWidth: true }
                            Text {
                                text: "WAV"
                                color: window.textPrimary
                                font.pixelSize: 12
                                font.weight: Font.Medium
                            }
                        }
                    }
                }

                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: outputColumn.implicitHeight + 36
                    radius: 10
                    color: window.surface
                    border.color: window.borderColor

                    ColumnLayout {
                        id: outputColumn
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.leftMargin: 18
                        anchors.rightMargin: 14
                        spacing: 12

                        SectionLabel { text: "DESTINATION" }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 10

                            AppIcon {
                                source: "folder.svg"
                                iconSize: 17
                            }

                            Text {
                                Layout.fillWidth: true
                                text: controller.outputFolder
                                color: window.textSecondary
                                font.pixelSize: 12
                                elide: Text.ElideMiddle
                            }

                            IconButton {
                                iconSource: "edit.svg"
                                tooltip: "Change output folder"
                                enabled: !controller.busy
                                onClicked: controller.chooseOutputFolder()
                            }
                        }
                    }
                }

                Rectangle {
                    id: activityPanel
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumHeight: 190
                    radius: 10
                    color: window.surface
                    border.color: window.borderColor

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 18
                        spacing: 10

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 9

                            Rectangle {
                                width: 7
                                height: 7
                                radius: 4
                                color: controller.busy ? window.textPrimary : window.textTertiary
                            }

                            Text {
                                Layout.fillWidth: true
                                text: controller.status
                                color: window.textPrimary
                                font.pixelSize: 13
                                font.weight: Font.Medium
                                elide: Text.ElideRight
                            }

                            BusyIndicator {
                                visible: controller.indeterminate
                                running: visible
                                implicitWidth: 18
                                implicitHeight: 18
                            }
                        }

                        Text {
                            Layout.fillWidth: true
                            text: controller.detail
                            color: window.textSecondary
                            font.pixelSize: 12
                            wrapMode: Text.Wrap
                        }

                        ProgressBar {
                            Layout.fillWidth: true
                            visible: controller.busy || controller.progress > 0
                            from: 0
                            to: 1
                            value: controller.progress
                            background: Rectangle {
                                implicitHeight: 4
                                radius: 2
                                color: window.borderColor
                            }
                            contentItem: Item {
                                implicitHeight: 4
                                Rectangle {
                                    width: parent.width * parent.parent.visualPosition
                                    height: parent.height
                                    radius: 2
                                    color: window.textPrimary
                                }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            visible: controller.resultStems.length > 0

                            SectionLabel { text: "RESULTS" }
                            Item { Layout.fillWidth: true }
                            Text {
                                text: controller.resultStems.length.toString()
                                color: window.textTertiary
                                font.pixelSize: 11
                            }
                        }

                        ListView {
                            id: resultList
                            objectName: "resultList"
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            visible: controller.resultStems.length > 0
                            model: controller.resultStems
                            spacing: 8
                            clip: true
                            boundsBehavior: Flickable.StopAtBounds
                            ScrollBar.vertical: ScrollBar {
                                policy: resultList.contentHeight > resultList.height
                                    ? ScrollBar.AlwaysOn
                                    : ScrollBar.AsNeeded
                            }

                            delegate: Rectangle {
                                required property var modelData
                                width: resultList.width - (resultList.contentHeight > resultList.height ? 10 : 0)
                                height: 126
                                radius: 8
                                color: window.surfaceRaised
                                border.color: window.borderColor

                                ColumnLayout {
                                    anchors.fill: parent
                                    anchors.margins: 12
                                    spacing: 5

                                    RowLayout {
                                        Layout.fillWidth: true
                                        spacing: 8

                                        Text {
                                            Layout.fillWidth: true
                                            text: modelData.displayName
                                            color: window.textPrimary
                                            font.pixelSize: 13
                                            font.weight: Font.DemiBold
                                            elide: Text.ElideRight
                                        }

                                        Rectangle {
                                            implicitWidth: typeText.implicitWidth + 12
                                            implicitHeight: 22
                                            radius: 6
                                            color: window.surfaceHover
                                            border.color: window.borderStrongColor

                                            Text {
                                                id: typeText
                                                anchors.centerIn: parent
                                                text: modelData.kindLabel
                                                color: window.textSecondary
                                                font.pixelSize: 10
                                                font.weight: Font.Medium
                                            }
                                        }
                                    }

                                    Text {
                                        Layout.fillWidth: true
                                        text: modelData.sourceFamily + " · " + modelData.confidenceText
                                        color: window.textSecondary
                                        font.pixelSize: 11
                                        elide: Text.ElideRight
                                    }

                                    Text {
                                        Layout.fillWidth: true
                                        text: modelData.qualityState + " · " + modelData.activityText
                                        color: window.textSecondary
                                        font.pixelSize: 11
                                        elide: Text.ElideRight
                                        ToolTip.visible: qualityHover.containsMouse
                                        ToolTip.text: modelData.qualityText
                                        ToolTip.delay: 450

                                        MouseArea {
                                            id: qualityHover
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            acceptedButtons: Qt.NoButton
                                        }
                                    }

                                    Divider { Layout.fillWidth: true }

                                    RowLayout {
                                        Layout.fillWidth: true
                                        spacing: 7

                                        AppIcon {
                                            source: "file-audio.svg"
                                            iconSize: 14
                                            opacity: 0.7
                                        }

                                        Text {
                                            id: resultPath
                                            Layout.fillWidth: true
                                            text: modelData.path
                                            color: window.textTertiary
                                            font.pixelSize: 10
                                            elide: Text.ElideMiddle
                                            ToolTip.visible: pathHover.containsMouse
                                            ToolTip.text: modelData.path
                                            ToolTip.delay: 450

                                            MouseArea {
                                                id: pathHover
                                                anchors.fill: parent
                                                hoverEnabled: true
                                                acceptedButtons: Qt.NoButton
                                            }
                                        }

                                        Text {
                                            text: modelData.outputFormat
                                            color: window.textTertiary
                                            font.pixelSize: 10
                                            font.weight: Font.Medium
                                        }
                                    }
                                }
                            }
                        }

                        Item {
                            Layout.fillHeight: true
                            visible: controller.resultStems.length === 0
                        }
                    }
                }
            }
        }

        Rectangle {
            Layout.fillWidth: true
            implicitHeight: 58
            radius: 10
            color: window.surface
            border.color: window.borderColor

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 14
                anchors.rightMargin: 10
                spacing: 10

                Text {
                    Layout.fillWidth: true
                    text: controller.inputPath.length > 0
                        ? controller.inputName
                        : "Select an audio file to continue"
                    color: controller.inputPath.length > 0 ? window.textSecondary : window.textTertiary
                    font.pixelSize: 12
                    elide: Text.ElideMiddle
                }

                SecondaryButton {
                    visible: controller.resultFiles.length > 0 && !controller.busy
                    text: "Open folder"
                    iconSource: "external.svg"
                    onClicked: controller.openOutputFolder()
                }

                SecondaryButton {
                    visible: controller.busy
                    text: "Cancel"
                    iconSource: "x.svg"
                    onClicked: controller.cancel()
                }

                PrimaryButton {
                    visible: !controller.busy
                    text: controller.resultFiles.length > 0 ? "Run again" : "Separate"
                    iconSource: "play.svg"
                    enabled: controller.canStart
                    onClicked: controller.startSeparation()
                }
            }
        }
    }
}
