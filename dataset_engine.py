"""
This module handles parsing the Two-Block TVC CSV file layout.
Block 1 starts at Column B without Line ID; Block 2 starts at Column A with Line ID.

Author: Nahum Budin
Date:   06-July-2026
Version: 3.3 Stable cross-platform parsing alignment with translated MIDI routing.
"""

import csv
import random
import time
import os
import requests
from dataclasses import dataclass
from raspi_synth_client import RaspiSynthClient


@dataclass
class ParamConfig:
    module_id: int
    sub_module_id: int
    param_id: int
    value: int


class DatasetGeneratorEngine:
    """Parses structural block TVC CSV files and sequences HTTP commands universally."""

    def __init__(self, client: RaspiSynthClient, ui_callback=None):
        self.client = client
        self.ui_callback = ui_callback
        self.is_running = False

        self.current_execution_index = 0
        self.valid_rows = []
        self.fixed_params = []

    def parse_block1_line(self, row: list) -> list[ParamConfig]:
        params = []
        for i in range(0, len(row), 4):
            if i + 3 < len(row):
                m_str = row[i].strip()
                s_str = row[i+1].strip()
                p_str = row[i+2].strip()
                v_str = row[i+3].strip()

                if m_str and s_str and p_str and v_str:
                    params.append(ParamConfig(
                        module_id=int(m_str),
                        sub_module_id=int(s_str),
                        param_id=int(p_str),
                        value=int(v_str)
                    ))
        return params

    def parse_block2_line(self, row: list) -> tuple[int, list[ParamConfig]]:
        row_num = int(row[0].strip())
        params = []
        for i in range(1, len(row), 4):
            if i + 3 < len(row):
                m_str = row[i].strip()
                s_str = row[i+1].strip()
                p_str = row[i+2].strip()
                v_str = row[i+3].strip()

                if m_str and s_str and p_str and v_str:
                    params.append(ParamConfig(
                        module_id=int(m_str),
                        sub_module_id=int(s_str),
                        param_id=int(p_str),
                        value=int(v_str)
                    ))
        return row_num, params

    def run(self, csv_path: str, log_path: str, rec_path: str, start_line: int, channel: int,
            min_note: int, max_note: int, min_vel: int, max_vel: int,
            note_on_delay: float, note_off_delay: float, step_delay: float):

        self.is_running = True
        csv_filename = os.path.basename(csv_path)
        target_midi_channel = channel - 1

        if not self.valid_rows:
            self.current_execution_index = 0
            self.valid_rows = []
            self.fixed_params = []

            try:
                with open(csv_path, mode='r', newline='', encoding='utf-8') as f:
                    all_rows = list(csv.reader(f, delimiter=','))

                if len(all_rows) < 7:
                    if self.ui_callback:
                        self.ui_callback("Finished", "Error: CSV layout is too short.", 0, 0, 0, 100, 0, 0, 0.0)
                    return

                row_3_raw = all_rows[2]
                if len(row_3_raw) > 1:
                    self.fixed_params = self.parse_block1_line(row_3_raw[1:])

                for row in all_rows[6:]:
                    if row and len(row) > 0 and row[0].strip().isdigit():
                        if int(row[0].strip()) >= start_line:
                            self.valid_rows.append(row)

            except Exception as e:
                if self.ui_callback:
                    self.ui_callback("Finished", f"CSV Parsing Error: {str(e)}", 0, 0, 0, 100, 0, 0, 0.0)
                return

        total = len(self.valid_rows)
        if total == 0 and self.ui_callback:
            self.ui_callback("Finished", "No matching iterative lines found.", 0, 0, 0, 100, 0, 0, 0.0)
            return

        single_row_duration = note_on_delay + note_off_delay + step_delay
        clean_path = rec_path.replace('\\', '/').rstrip('/')
        last_dir_name = clean_path.split('/')[-1] if '/' in clean_path else clean_path
        if not last_dir_name:
            last_dir_name = "rec"
        base_dir = clean_path + '/'

        if self.current_execution_index == 0 and self.fixed_params:
            if self.ui_callback:
                self.ui_callback("Sending Fixed Init Parameters", "-", 0, 0, 0, 0, total, total, total * single_row_duration)
            try:
                for fp in self.fixed_params:
                    self.client.set_param(fp.module_id, fp.sub_module_id, fp.param_id, fp.value)
                time.sleep(0.2)
            except Exception:
                self.is_running = False
                if self.ui_callback:
                    self.ui_callback("NETWORK_DROP_PAUSED", "-", 0, 0, 0, 0, total, total, total * single_row_duration)
                return

        with open(log_path, mode='a', encoding='utf-8') as log_file:
            while self.current_execution_index < total:
                if not self.is_running: break

                row = self.valid_rows[self.current_execution_index]
                try:
                    row_num, params = self.parse_block2_line(row)
                except (ValueError, IndexError):
                    self.current_execution_index += 1
                    continue

                filename = f"{last_dir_name}_sample_row_{row_num}.mp3"
                full_recording_path = f"{base_dir}{filename}"
                pct = int((self.current_execution_index / total) * 100)

                remaining = total - self.current_execution_index
                eta_seconds = remaining * single_row_duration

                def upd(step, n=0, v=0):
                    if self.ui_callback:
                        self.ui_callback(step, filename, row_num, n, v, pct, total, remaining, eta_seconds)

                try:
                    upd("Sending Parameters")
                    for p in params:
                        self.client.set_param(p.module_id, p.sub_module_id, p.param_id, p.value)

                    upd("Recording ON")
                    self.client.set_recording_path(full_recording_path)
                    self.client.start_recording()

                    n, v = random.randint(min_note, max_note), random.randint(min_vel, max_vel)
                    upd("Note ON", n, v)
                    self.client.send_note_on(target_midi_channel, n, v)
                    time.sleep(note_on_delay)

                    upd("Note OFF", n, v)
                    self.client.send_note_off(target_midi_channel, n)
                    time.sleep(note_off_delay)

                    upd("Recording OFF", n, v)
                    self.client.stop_recording()

                except (requests.exceptions.RequestException, Exception):
                    self.is_running = False
                    if self.ui_callback:
                        self.ui_callback("NETWORK_DROP_PAUSED", filename, row_num, 0, 0, pct, total, remaining, eta_seconds)
                    return

                log_file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {csv_filename} - Executed Row {row_num}\n")
                log_file.flush()

                self.current_execution_index += 1
                time.sleep(step_delay)

        if self.ui_callback and self.current_execution_index >= total:
            self.ui_callback("Completed", "-", "-", 0, 0, 100, total, 0, 0.0)
            self.valid_rows = []
        self.is_running = False

    def stop(self):
        """Safely interrupts, stops, and resets the dataset generation loop."""
        self.is_running = False
        # Instantly push the pointer to the end to force the active loop to terminate
        self.current_execution_index = len(self.valid_rows) if self.valid_rows else 0
        self.valid_rows = []