"""Read codec string fields from container records and elementary streams."""


def _annex_b_nals(data):
    # The three-byte prefix also matches four-byte start codes. Discard
    # padding so a short NAL cannot borrow bytes from the next start code.
    for nal in data.split(b"\x00\x00\x01")[1:]:
        yield nal.rstrip(b"\x00")


def _has_idr(data, config, hevc):
    """Identify a closed random access point in an AVC or HEVC packet."""
    def is_idr(header):
        if hevc:
            return ((header >> 1) & 63) in (19, 20)
        return (header & 31) == 5

    offset = 21 if hevc else 4
    if config and config[0] == 1 and len(config) > offset:
        # avcC / hvcC: each NAL has a length prefix.
        prefix = (config[offset] & 3) + 1
        pos = 0
        while pos + prefix < len(data):
            size = int.from_bytes(data[pos:pos + prefix], "big")
            pos += prefix
            if size and pos + size <= len(data) and is_idr(data[pos]):
                return True
            pos += size
        return False
    return any(is_idr(nal[0]) for nal in _annex_b_nals(data) if nal)


def _hevc_profile_tier_level(data):
    """Return the 12 general profile/tier/level bytes from hvcC or an SPS."""
    if data.startswith(b"\x01"):  # HEVCDecoderConfigurationRecord version 1
        return data[1:13] if len(data) >= 13 else None

    for nal in _annex_b_nals(data):
        # HEVC SPS (type 33), two-byte NAL header, nonzero temporal_id_plus1.
        if len(nal) < 15 or nal[0] >> 1 != 33 or not (nal[1] & 7):
            continue
        # Remove emulation prevention bytes before skipping the first SPS
        # byte (VPS id, sub-layer count and temporal nesting flag).
        rbsp = nal[2:].replace(b"\x00\x00\x03", b"\x00\x00")
        if len(rbsp) >= 13:
            return rbsp[1:13]
    return None


def _av1_sequence_header(data):
    """Find the sequence header payload in FFmpeg's low-overhead OBU stream."""
    data = memoryview(data)
    while data:
        header = data[0]
        if header & 0x81:  # forbidden or reserved bit
            return None
        start = 2 if header & 4 else 1  # optional extension byte
        if header & 2:  # leb128 payload size, up to eight bytes
            size = 0
            for i, byte in enumerate(data[start:start + 8]):
                start += 1
                size |= (byte & 0x7f) << (7 * i)
                if not byte & 0x80:
                    break
            else:
                return None
            end = start + size
        else:
            end = len(data)
        if end > len(data):
            return None
        if header >> 3 == 1:
            return data[start:end]
        data = data[end:]
    return None


def _av1_config(data):
    """Return profile, level, tier and bit depth for operating point zero."""
    if data.startswith(b"\x81"):  # AV1CodecConfigurationRecord, version 1
        if len(data) < 4:
            return None
        depth = (12 if data[2] & 0x20 else 10) if data[2] & 0x40 else 8
        return data[1] >> 5, data[1] & 31, data[2] >> 7, depth

    # IVF and elementary streams contain a sequence_header_obu instead of
    # av1C. Skip the variable-length timing and tool fields up to color_config.
    payload = _av1_sequence_header(data)
    if not payload:
        return None
    bits = ((byte >> shift) & 1 for byte in payload for shift in range(7, -1, -1))

    def read(n):
        value = 0
        for _ in range(n):
            value = (value << 1) | next(bits)
        return value

    try:
        profile = read(3)
        read(1)  # still_picture
        reduced = read(1)
        if reduced:
            level, tier = read(5), 0
        else:
            delay_bits = 0
            if read(1):  # timing_info_present_flag
                read(64)
                if read(1):  # equal_picture_interval: skip a UVLC
                    zeros = 0
                    while not read(1):
                        zeros += 1
                        if zeros > 32:
                            return None
                    if zeros < 32:
                        read(zeros)
                if read(1):  # decoder_model_info_present_flag
                    delay_bits = read(5) + 1
                    read(42)
            initial_delay = read(1)
            for i in range(read(5) + 1):
                read(12)  # operating_point_idc
                op_level = read(5)
                op_tier = read(1) if op_level > 7 else 0
                if i == 0:
                    level, tier = op_level, op_tier
                if delay_bits and read(1):
                    read(2 * delay_bits + 1)
                if initial_delay and read(1):
                    read(4)
        width_bits, height_bits = read(4) + 1, read(4) + 1
        read(width_bits + height_bits)
        if not reduced and read(1):  # frame_id_numbers_present_flag
            read(7)
        read(3)  # superblock and intra tools
        if not reduced:
            read(4)  # inter tools
            order_hint = read(1)
            if order_hint:
                read(2)
            choose_screen_tools = read(1)
            if choose_screen_tools or read(1):  # seq_force_screen_content_tools
                if not read(1):  # seq_choose_integer_mv
                    read(1)
            if order_hint:
                read(3)
        read(3)  # superres, CDEF, restoration
        depth = 8
        if read(1):  # high_bitdepth
            depth = 12 if profile == 2 and read(1) else 10
        return profile, level, tier, depth
    except StopIteration:
        return None  # truncated sequence header
