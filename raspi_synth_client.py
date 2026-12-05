"""
Implements methods to handle a REST commands to the Raspberry Pi
AdjHeart Modular Synthesizer application.

Author: Nahum Budin
Date:   28-June-2026
Version: 1.0 Initial.
"""

from raspi_http_bridge import RaspiBridgeClient
import dataset_defines as df


class RaspiSynthClient:
    def __init__(self, client: RaspiBridgeClient):
        self.synth_client = client
        self.recording_path = ""
        self.recording_path_sent = False
        self.recording_is_on = False

    def update_base_url(self, ip: str, port: int):
        """Updates the synthesizer connection endpoint dynamically."""
        self.synth_client.update_base_url(ip, port)

    def set_param(self, module_id: int, sub_module_id: int, param_id: int, val) -> bool:
        return self.synth_client.set_param(module_id, sub_module_id, param_id, val)

    def send_note_on(self, channel: int, note: int, velocity: int) -> bool:
        if 16 < channel < 0:
            print(f"[Client Note On Error] MIDI channel out of range")
            return False

        if 127 < note < 0:
            print(f"[Client Note On Error] MIDI note out of range")
            return False

        if 127 < velocity < 0:
            print(f"[Client Note On Error] MIDI velocity out of range")
            return False

        first_byte = 0x90 + channel
        binary_payload = bytes([first_byte, note, velocity])
        self.synth_client.set_param(df.MODULE_ANALOG_SYNTH, 0, 0, binary_payload)

    def send_note_off(self, channel: int, note: int) -> bool:
        if 16 < channel < 0:
            print(f"[Client Note Off Error] MIDI channel out of range")
            return False

        if 127 < note < 0:
            print(f"[Client Note Off Error] MIDI note out of range")
            return False

        first_byte = 0x80 + channel
        binary_payload = bytes([first_byte, note, 0])
        self.synth_client.set_param(df.MODULE_ANALOG_SYNTH, 0, 0, binary_payload)

    def set_recording_path(self, recording_path: str) -> bool:
        if recording_path == "":
            print(f"[Client Set Recording Path Error] Recording path is empty")
            return False

        self.recording_path = recording_path
        self.synth_client.set_param(df.MODULE_AUDIO_RECORDER, 0, df.COMMAND_RECORDER_SET_MP3_PATH, self.recording_path)
        self.recording_path_sent = True

    def start_recording(self):
        if not self.recording_path_sent:
            print(f"[Client Start Recording Error] Starting recording before setting path")
            return False

        if self.recording_path == "":
            print(f"[Client Start Recording Error] Recording path is empty")
            return False

        self.synth_client.set_param(df.MODULE_AUDIO_RECORDER, 0, df.COMMAND_RECORDER_START_RECORDING, 1)
        self.recording_is_on = True

    def stop_recording(self):
        self.synth_client.set_param(df.MODULE_AUDIO_RECORDER, 0, df.COMMAND_RECORDER_STOP_RECORDING, 0)
        if not self.recording_is_on:
            print(f"[Client Stop Recording Error] Recording is not ON")
        self.recording_is_on = False


if __name__ == "__main__":

    from raspi_synth_client import RaspiSynthClient
    import time

    # 1. Instantiate the bridge controller class using your Pi coordinates
    client = RaspiBridgeClient(ip="192.168.3.20", port=8080)
    print("Raspi Bridge Client Class Instantiated.\n" + "=" * 60)

    # 2. Instantiate the Rasp Synth Client
    raspi_client = RaspiSynthClient(client)

    # 3. Test the commands
    raspi_client.set_recording_path("/home/pi/AdjRaspiSynth5qtApp_2/Recordings/RemoteRec_1.mp3")
    time.sleep(0.5)

    raspi_client.start_recording()
    time.sleep(0.1)

    raspi_client.send_note_on(0xF, 0x36, 0x5F)
    time.sleep(2.0)

    raspi_client.send_note_off(0xF, 0x36)
    time.sleep(3.0)

    raspi_client.stop_recording()

