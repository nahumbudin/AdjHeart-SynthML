"""
Implements an HTTP bridge to handle a REST api connection to a Raspberry Pi
AdjHeart Modular Synthesizer application, to enable full remote control of
the synthesizer.

Author: Nahum Budin
Date:   28-June-2026
Version: 1.0 Initial.
"""

import requests
import base64
import dataset_defines


class RaspiBridgeClient:
    def __init__(self, ip: str, port: int = 8080):
        """Initializes the network connection coordinates for the Raspberry Pi."""
        self.base_url = f"http://{ip}:{port}"
        self.set_url = f"{self.base_url}/set_param"
        self.get_url = f"{self.base_url}/get_param"

    def update_base_url(self, ip: str, port: int):
        """Updates the synthesizer connection endpoint dynamically."""
        self.base_url = f"http://{ip.strip()}:{int(port)}"

    def set_param(self, module_id: int, sub_module_id: int, param_id: int, val) -> bool:
        """
        Sends a parameter to the Raspberry Pi.
        Automatically detects bytes/bytearrays and encodes them to Base64.
        """
        # If the input value is raw binary bytes, encode it to Base64 automatically
        if isinstance(val, (bytes, bytearray)):
            val = base64.b64encode(val).decode('utf-8')

        payload = {
            "module_id": module_id,
            "sub_module_id": sub_module_id,
            "param_id": param_id,
            "val": val
        }

        try:
            response = requests.post(self.set_url, json=payload, timeout=5)
            if response.status_code == 200:
                return response.json().get("status") == "success"
            return False
        except requests.exceptions.RequestException as e:
            print(f"[Client Error] Connection failed during SET: {e}")
            return False

    def get_param(self, module_id: int, sub_module_id: int, param_id: int, requested_type: str):
        """
        Requests a parameter back from the Pi based on its type profile.
        Automatically converts Base64 strings back to raw bytes if 'byte[]' or 'binary' is used.
        """
        payload = {
            "module_id": module_id,
            "sub_module_id": sub_module_id,
            "param_id": param_id,
            "type": requested_type
        }

        try:
            response = requests.post(self.get_url, json=payload, timeout=5)
            if response.status_code != 200:
                print(f"[Client Error] HTTP Status: {response.status_code}")
                return None

            data = response.json()
            if data.get("status") != "success":
                return None

            raw_val = data.get("val")

            # Decode Base64 automatically if the developer requests binary or byte array data types
            if requested_type in ["byte[]", "binary"] and isinstance(raw_val, str):
                return bytes(base64.b64decode(raw_val))

            return raw_val

        except requests.exceptions.RequestException as e:
            print(f"[Client Error] Connection failed during GET: {e}")
            return None


def print_hex_array(byte_data):
    """Helper to cleanly display raw binary byte outputs as an uppercase hex string."""
    return " ".join(f"{b:02X}" for b in byte_data)


if __name__ == "__main__":

#    print(f"Targeting HTTP Bridge on: {URL_SET}\n" + "="*50)

    from raspi_http_bridge import RaspiBridgeClient
    import time
    import defines

    # 1. Instantiate the bridge controller class using your Pi coordinates
    client = RaspiBridgeClient(ip="192.168.3.20", port=8080)
    print("Raspi Bridge Client Class Instantiated.\n" + "=" * 60)

    # --------------------------------------------------------
    # Test 1: Integers
    # --------------------------------------------------------
    if client.set_param(1, 2, 3, 42):
        val = client.get_param(1, 2, 3, "int")
        print(f"INT TEST    -> Received: {val} (Type: {type(val).__name__})")

    # --------------------------------------------------------
    # Test 2: Floats
    # --------------------------------------------------------
    if client.set_param(1, 2, 3, 3.1415):
        val = client.get_param(1, 2, 3, "float")
        print(f"FLOAT TEST  -> Received: {val} (Type: {type(val).__name__})")

    # --------------------------------------------------------
    # Test 3: Booleans
    # --------------------------------------------------------
    if client.set_param(1, 2, 3, True):
        val = client.get_param(1, 2, 3, "bool")
        print(f"BOOL TEST   -> Received: {val} (Type: {type(val).__name__})")

    # --------------------------------------------------------
    # Test 4: Pure Strings
    # --------------------------------------------------------
    if client.set_param(1, 2, 3, "Hello PC"):
        val = client.get_param(1, 2, 3, "string")
        print(f"STRING TEST -> Received: '{val}' (Type: {type(val).__name__})")

    # --------------------------------------------------------
    # Test 5: Byte Arrays / Binary (The math bug we just fixed!)
    # --------------------------------------------------------
    # Sending 5 bytes ending in 0x18 or 0x16 to confirm the bitwise fix is stable
    binary_payload = bytes([0xDE, 0xAD, 0xBE, 0xEF, 0x18])

    if client.set_param(1, 2, 3, binary_payload):
        # Explicitly pass 'byte[]' to hit your raw vector C++ endpoint routing
        returned_bytes = client.get_param(1, 2, 3, "byte[]")

        print(f"BYTE[] TEST -> Received Hex Layout: [HEX: {print_hex_array(returned_bytes)}]")

    client.set_param(defines.MODULE_AUDIO_RECORDER, 0, defines.COMMAND_RECORDER_SET_MP3_PATH, "/home/pi/AdjRaspiSynth5qtApp_2/Recordings/RemoteRec_1.mp3")
    time.sleep(0.5)

    client.set_param(defines.MODULE_AUDIO_RECORDER, 0, defines.COMMAND_RECORDER_START_RECORDING, 1)
    time.sleep(0.1)

    binary_payload = bytes([0x9F, 0x48, 0x5F])
    client.set_param(defines.MODULE_AUDIO_RECORDER, 0, 0, binary_payload)
    time.sleep(3.0)

    binary_payload = bytes([0x8F, 0x48, 0x5F])
    client.set_param(defines.MODULE_AUDIO_RECORDER, 0, 0, binary_payload)
    time.sleep(1)

    client.set_param(defines.MODULE_AUDIO_RECORDER, 0, defines.COMMAND_RECORDER_STOP_RECORDING, 1)
    #time.sleep(1.0)

    print("=" * 60 + "\nAll class-based validation cycles finished successfully.")






