(function () {
  const VERSION = 5;
  const SIZE = 17 + VERSION * 4;
  const DATA_CODEWORDS = 108;
  const ECC_CODEWORDS = 26;

  function render(text, target, options) {
    const modules = encode(text);
    const scale = options?.scale || 5;
    const quiet = options?.quiet || 4;
    const canvas = document.createElement("canvas");
    const total = SIZE + quiet * 2;
    canvas.width = total * scale;
    canvas.height = total * scale;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#111";
    for (let y = 0; y < SIZE; y += 1) {
      for (let x = 0; x < SIZE; x += 1) {
        if (modules[y][x]) {
          ctx.fillRect((x + quiet) * scale, (y + quiet) * scale, scale, scale);
        }
      }
    }
    target.textContent = "";
    target.appendChild(canvas);
    return canvas;
  }

  function encode(text) {
    const bytes = new TextEncoder().encode(text);
    if (bytes.length > 106) {
      throw new Error("二维码链接过长，请使用更短的 PC 地址");
    }
    const data = makeDataCodewords(bytes);
    const ecc = reedSolomon(data, ECC_CODEWORDS);
    const codewords = data.concat(ecc);
    const modules = makeMatrix();
    const reserved = makeReserved();
    drawFunctionPatterns(modules, reserved);
    drawCodewords(modules, reserved, codewords);
    applyMask(modules, reserved);
    drawFormatBits(modules, reserved);
    return modules;
  }

  function makeDataCodewords(bytes) {
    const bits = [];
    appendBits(bits, 0x4, 4);
    appendBits(bits, bytes.length, 8);
    bytes.forEach((value) => appendBits(bits, value, 8));
    appendBits(bits, 0, Math.min(4, DATA_CODEWORDS * 8 - bits.length));
    while (bits.length % 8 !== 0) {
      bits.push(0);
    }
    const data = [];
    for (let i = 0; i < bits.length; i += 8) {
      data.push(bits.slice(i, i + 8).reduce((acc, bit) => (acc << 1) | bit, 0));
    }
    for (let pad = 0xec; data.length < DATA_CODEWORDS; pad ^= 0xec ^ 0x11) {
      data.push(pad);
    }
    return data;
  }

  function appendBits(bits, value, length) {
    for (let i = length - 1; i >= 0; i -= 1) {
      bits.push((value >>> i) & 1);
    }
  }

  function makeMatrix() {
    return Array.from({ length: SIZE }, () => Array(SIZE).fill(false));
  }

  function makeReserved() {
    return Array.from({ length: SIZE }, () => Array(SIZE).fill(false));
  }

  function setFunction(modules, reserved, x, y, value) {
    if (x < 0 || y < 0 || x >= SIZE || y >= SIZE) {
      return;
    }
    modules[y][x] = Boolean(value);
    reserved[y][x] = true;
  }

  function drawFunctionPatterns(modules, reserved) {
    drawFinder(modules, reserved, 3, 3);
    drawFinder(modules, reserved, SIZE - 4, 3);
    drawFinder(modules, reserved, 3, SIZE - 4);
    drawAlignment(modules, reserved, 30, 30);
    for (let i = 0; i < SIZE; i += 1) {
      if (!reserved[6][i]) setFunction(modules, reserved, i, 6, i % 2 === 0);
      if (!reserved[i][6]) setFunction(modules, reserved, 6, i, i % 2 === 0);
    }
    setFunction(modules, reserved, 8, 4 * VERSION + 9, true);
    reserveFormatAreas(reserved);
  }

  function drawFinder(modules, reserved, cx, cy) {
    for (let dy = -4; dy <= 4; dy += 1) {
      for (let dx = -4; dx <= 4; dx += 1) {
        const x = cx + dx;
        const y = cy + dy;
        const dist = Math.max(Math.abs(dx), Math.abs(dy));
        setFunction(modules, reserved, x, y, dist !== 2 && dist !== 4);
      }
    }
  }

  function drawAlignment(modules, reserved, cx, cy) {
    for (let dy = -2; dy <= 2; dy += 1) {
      for (let dx = -2; dx <= 2; dx += 1) {
        const dist = Math.max(Math.abs(dx), Math.abs(dy));
        setFunction(modules, reserved, cx + dx, cy + dy, dist !== 1);
      }
    }
  }

  function reserveFormatAreas(reserved) {
    for (let i = 0; i < 9; i += 1) {
      if (i !== 6) {
        reserved[8][i] = true;
        reserved[i][8] = true;
      }
    }
    for (let i = 0; i < 8; i += 1) {
      reserved[SIZE - 1 - i][8] = true;
      reserved[8][SIZE - 1 - i] = true;
    }
  }

  function drawCodewords(modules, reserved, codewords) {
    const bits = [];
    codewords.forEach((value) => appendBits(bits, value, 8));
    let bitIndex = 0;
    let upward = true;
    for (let right = SIZE - 1; right >= 1; right -= 2) {
      if (right === 6) {
        right -= 1;
      }
      for (let vert = 0; vert < SIZE; vert += 1) {
        const y = upward ? SIZE - 1 - vert : vert;
        for (let j = 0; j < 2; j += 1) {
          const x = right - j;
          if (!reserved[y][x]) {
            modules[y][x] = bitIndex < bits.length ? Boolean(bits[bitIndex]) : false;
            bitIndex += 1;
          }
        }
      }
      upward = !upward;
    }
  }

  function applyMask(modules, reserved) {
    for (let y = 0; y < SIZE; y += 1) {
      for (let x = 0; x < SIZE; x += 1) {
        if (!reserved[y][x] && (x + y) % 2 === 0) {
          modules[y][x] = !modules[y][x];
        }
      }
    }
  }

  function drawFormatBits(modules, reserved) {
    const bits = getFormatBits();
    for (let i = 0; i <= 5; i += 1) setFunction(modules, reserved, 8, i, getBit(bits, i));
    setFunction(modules, reserved, 8, 7, getBit(bits, 6));
    setFunction(modules, reserved, 8, 8, getBit(bits, 7));
    setFunction(modules, reserved, 7, 8, getBit(bits, 8));
    for (let i = 9; i < 15; i += 1) setFunction(modules, reserved, 14 - i, 8, getBit(bits, i));
    for (let i = 0; i < 8; i += 1) setFunction(modules, reserved, SIZE - 1 - i, 8, getBit(bits, i));
    for (let i = 8; i < 15; i += 1) setFunction(modules, reserved, 8, SIZE - 15 + i, getBit(bits, i));
    setFunction(modules, reserved, 8, SIZE - 8, true);
  }

  function getFormatBits() {
    const data = (1 << 3) | 0;
    let rem = data;
    for (let i = 0; i < 10; i += 1) {
      rem = (rem << 1) ^ (((rem >>> 9) & 1) * 0x537);
    }
    return ((data << 10) | rem) ^ 0x5412;
  }

  function getBit(value, index) {
    return ((value >>> index) & 1) !== 0;
  }

  function reedSolomon(data, degree) {
    const divisor = reedSolomonDivisor(degree);
    const result = Array(degree).fill(0);
    data.forEach((value) => {
      const factor = value ^ result.shift();
      result.push(0);
      for (let i = 0; i < degree; i += 1) {
        result[i] ^= multiply(divisor[i], factor);
      }
    });
    return result;
  }

  function reedSolomonDivisor(degree) {
    const result = Array(degree).fill(0);
    result[degree - 1] = 1;
    let root = 1;
    for (let i = 0; i < degree; i += 1) {
      for (let j = 0; j < degree; j += 1) {
        result[j] = multiply(result[j], root);
        if (j + 1 < degree) {
          result[j] ^= result[j + 1];
        }
      }
      root = multiply(root, 2);
    }
    return result;
  }

  function multiply(x, y) {
    let z = 0;
    for (let i = 7; i >= 0; i -= 1) {
      z = (z << 1) ^ ((z >>> 7) * 0x11d);
      z ^= ((y >>> i) & 1) * x;
    }
    return z & 0xff;
  }

  window.BearIP = window.BearIP || {};
  window.BearIP.SimpleQr = { render };
})();
