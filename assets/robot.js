// The page opens quietly. After a few seconds a small digital Filip peeks in from the side,
// waves, and starts a researcher's day: pancakes, work (and a spilled tea), a seminar, soccer
// with a friend, laundry, a letter from the editor, reading, sleep.
// Everything is drawn from the scene time, so pausing or resizing never breaks it.
// Hover: it stops and waves. Click: it slides off and breakdances (or wakes up).
(function () {
  var cv = document.getElementById('day'), c = cv.getContext('2d'), band = cv.parentNode;
  var btn = band.querySelector('.bot'), net = document.getElementById('net');
  var HT = 136, W = 0, R = 0, ox = 0, TAU = Math.PI * 2;
  var clock = 0, hover = false, hv = 0, dance = 0, ghost = false, seen = null, from = 0, to = 0, botX = 0;
  var C = { body: '#a9d8bc', head: '#d9efe3', limb: '#86bb9d', dark: '#1d3128', gold: '#f2c879', cream: '#f3ead7',
    wood: '#c0925f', wood2: '#99703f', coral: '#e2937a', blue: '#93b9cb', sage: '#6f9d85', white: '#fbfaf5', line: '#c9d8cf', navy: '#3d5479', navy2: '#4c668f', hair: '#4b382c', collar: '#b5d1e6' };

  // ---------- helpers ----------
  function cl(v) { return v < 0 ? 0 : v > 1 ? 1 : v }
  function sg(t, a, b) { return cl((t - a) / (b - a)) }
  function io(u) { return u * u * (3 - 2 * u) }
  function back(u) { u = cl(u) - 1; return 1 + 2.4 * u * u * u + 1.4 * u * u }
  function mix(a, b, u) { return a + (b - a) * u }
  function bump(t, a, b) { return Math.sin(Math.PI * sg(t, a, b)) }
  function X(f) { return ox + R * f }
  function pop(t, d) { return back(sg(t, 0, .45)) * (1 - io(sg(t, d - .4, d))) }
  function at(x, s, fn) { if (s < .02) return; c.save(); c.translate(x, 0); c.scale(.8 + .2 * Math.min(1, s), s); fn(); c.restore() }
  function box(x, y, w, h, r, f) { c.fillStyle = f; c.beginPath(); c.roundRect(x, y, w, h, r); c.fill() }
  function dot(x, y, r, f) { c.fillStyle = f; c.beginPath(); c.arc(x, y, r, 0, TAU); c.fill() }
  function oval(x, y, a, b, f) { c.fillStyle = f; c.beginPath(); c.ellipse(x, y, a, b, 0, 0, TAU); c.fill() }
  function ln(p, w, s) { c.strokeStyle = s; c.lineWidth = w; c.lineCap = c.lineJoin = 'round'; c.beginPath(); c.moveTo(p[0], p[1]); for (var i = 2; i < p.length; i += 2) c.lineTo(p[i], p[i + 1]); c.stroke() }
  function txt(s, x, y, size, a, f) { c.globalAlpha = cl(a); c.fillStyle = f || C.white; c.font = '600 ' + size + 'px "Source Serif 4",Georgia,serif'; c.textAlign = 'center'; c.fillText(s, x, y); c.globalAlpha = 1 }
  function shade(x, w) { oval(x, 0, w, 2.6, 'rgba(10,25,18,.22)') }
  function zzz(x, y) { for (var i = 0; i < 3; i++) { var u = (clock * .4 + i / 3) % 1; txt('z', x + 5 * Math.sin(u * 5) + u * 13, y - u * 30, 9 + u * 6, Math.sin(Math.PI * u) * .9) } }
  function bubble(s, x, y, u) {
    if (u <= .02) return; c.save(); c.translate(x, y); c.scale(u, u);
    c.fillStyle = C.white; c.beginPath(); c.roundRect(-15, -22, 30, 18, 8); c.fill(); c.beginPath(); c.moveTo(-5, -5); c.lineTo(-7, 2); c.lineTo(3, -5); c.fill();
    c.fillStyle = C.dark; c.font = '700 14px "Source Serif 4",Georgia,serif'; c.textAlign = 'center'; c.fillText(s, 0, s === '***' ? -5 : -8.500); c.restore();
  }

  function say(s, x, y, u, a) {
    if (u <= .02) return; c.font = '600 10.5px Inter,sans-serif'; var w = c.measureText(s).width / 2 + 8, m = Math.max(w + 3, Math.min(W - w - 3, x));
    c.save(); c.globalAlpha = a == null ? 1 : a; c.translate(x, y); c.scale(u, u); c.fillStyle = C.white; c.beginPath(); c.roundRect(m - x - w, -23, w * 2, 18, 8); c.fill(); c.beginPath(); c.moveTo(-4, -6); c.lineTo(-1, 2); c.lineTo(4, -6); c.fill();
    c.fillStyle = C.dark; c.textAlign = 'center'; c.fillText(s, m - x, -10.300); c.restore(); c.globalAlpha = 1;
  }
  // ---------- robot ----------
  function jersey(x, y, rot, k, mud) {
    c.save(); c.translate(x, y); c.rotate(rot); c.scale(k, k);
    c.fillStyle = C.coral; c.beginPath(); c.moveTo(-6, -.5); c.lineTo(6, -.5); c.lineTo(15, 4); c.lineTo(12, 10); c.lineTo(11.300, 9.500); c.lineTo(11.300, 18); c.quadraticCurveTo(0, 20, -11.300, 18); c.lineTo(-11.300, 9.500); c.lineTo(-12, 10); c.lineTo(-15, 4); c.closePath(); c.fill();
    ln([-4.500, 0, 0, 3, 4.500, 0], 1.700, C.white); c.fillStyle = C.white; c.font = '700 10.500px Inter,sans-serif'; c.textAlign = 'center'; c.fillText('7', 0, 14);
    [[-7, 6, 2], [6, 14, 2.600], [-5, 15, 2.200], [8, 5, 1.700], [1, 5, 1.500]].forEach(function (m, n) { var q = cl(mud * 1.600 - n * .15); if (q > 0) dot(m[0], m[1], m[2] * q, '#6b4a2f') });
    c.restore();
  }
  var sleeve = C.limb;
  function arm(s, hand) {
    var x0 = s * 10, y0 = -28, dx = hand[0] - x0, dy = hand[1] - y0, d = Math.hypot(dx, dy) || 1, M = 19;
    if (d > M) { dx *= M / d; dy *= M / d; d = M }
    var b = Math.sqrt(M * M - d * d) * .8, nx = -dy / d, ny = dx / d; if (nx * s + ny * .6 < 0) { nx = -nx; ny = -ny }
    c.strokeStyle = sleeve; c.lineWidth = 4.8; c.lineCap = 'round'; c.beginPath(); c.moveTo(x0, y0);
    c.quadraticCurveTo(x0 + dx / 2 + nx * b, y0 + dy / 2 + ny * b, x0 + dx, y0 + dy); c.stroke();
    dot(x0 + dx, y0 + dy, 3.3, C.head);
  }
  function face(o) {
    var l = o.look || 0, ly = o.ly || 0, e = o.eye || 'open';
    box(-16, -21, 32, 22, 8.500, C.head);
    box(-12.500 + l * 1.600, -16.500 + ly * .8, 25, 13, 6, C.dark);
    if ((e === 'open' || e === 'wide') && clock % 3.900 < .13) e = 'shut';
    [-1, 1].forEach(function (s) {
      var x = s * 5 + l * 3.600, y = -10 + ly * 2.300;
      if (e === 'shut') ln([x - 2.200, y, x + 2.200, y], 1.600, C.head);
      else if (e === 'dizzy') { ln([x - 2, y - 2, x + 2, y + 2], 1.500, C.head); ln([x - 2, y + 2, x + 2, y - 2], 1.500, C.head) }
      else if (e === 'happy') { c.strokeStyle = C.head; c.lineWidth = 1.700; c.lineCap = 'round'; c.beginPath(); c.arc(x, y + 1.300, 2.300, Math.PI * 1.100, Math.PI * 1.900); c.stroke() }
      else if (e === 'sleepy') { c.fillStyle = C.head; c.beginPath(); c.arc(x, y - .5, 2.400, 0, Math.PI); c.fill() }
      else oval(x, y, e === 'wide' ? 2.700 : 2, e === 'wide' ? 3 : 2.500, C.head);
    });
  }
  function hair() {
c.fillStyle = C.hair; c.beginPath(); c.moveTo(-16.800, -11); c.quadraticCurveTo(-17.500, -20, -11, -22.500); c.quadraticCurveTo(-9, -29, 1, -29.500); c.quadraticCurveTo(12, -30.500, 15, -23.500); c.quadraticCurveTo(17.500, -20, 16.800, -11); c.quadraticCurveTo(15.500, -14.500, 14, -17); c.quadraticCurveTo(4, -19.800, -4, -18.300); c.quadraticCurveTo(-10, -17.800, -14, -17); c.quadraticCurveTo(-15.500, -14.500, -16.800, -11); c.closePath(); c.fill();
    ln([-7, -21.500, -1, -27], 1.100, '#6e5441'); ln([-1, -21, 5, -27], 1.100, '#6e5441'); ln([5, -20.500, 11, -26], 1.100, '#6e5441');
  }
  function hatCap(k) { // nightcap
    if (k <= .02) return; c.save(); c.translate(0, -19); c.scale(k, k);
    c.fillStyle = C.blue; c.beginPath(); c.moveTo(-13, 0); c.quadraticCurveTo(-6, -19, 8, -15); c.quadraticCurveTo(19, -12, 21, -1); c.quadraticCurveTo(14, -7, 12, 0); c.fill();
    box(-14.500, -2.500, 28, 5, 2.500, C.white); dot(21, 1, 3.200, C.white); c.restore();
  }
  function hatChef(dy, sq) {
    c.save(); c.translate(0, -20 + dy); c.scale(1 + (1 - sq) * .5, sq);
    dot(-8, -11, 6.500, C.white); dot(8, -11, 6.500, C.white); dot(0, -14, 8, C.white);
    box(-10, -12, 20, 13, 2, C.white); ln([-9.500, -2.500, 9.500, -2.500], 1.200, C.line); c.restore();
  }
  function bot(o) {
    var up = o.up || 0, sq = o.sq || 1, L = o.L, Rr = o.R, w = o.ph != null, s = w ? Math.sin(o.ph) : 0, free = o.free || 1;
    if (ghost && !o.dancer && !o.friend) { seen = o; return } // away dancing: only the furniture stays
    var F = o.friend, me = !F; if (me) botX = o.x;
    sleeve = F ? C.limb : o.shirt > .5 ? C.head : C.navy;
    if (!o.noShade) oval(o.x, 0, 15 - Math.min(7, up * .2), 2.600, 'rgba(10,25,18,.25)');
    c.save(); c.translate(o.x, -up - (w ? Math.abs(Math.cos(o.ph)) * 1.500 : 0)); c.rotate(o.tilt || 0); c.scale(1 + (1 - sq) * .7, sq);
    if (o.flip) { c.translate(0, -28); c.rotate(o.flip); c.translate(0, 28) }
    var tc = o.turn ? Math.cos(o.turn) : 1, rear = tc < 0; if (o.turn) c.scale(Math.max(.22, Math.abs(tc)), 1);
    if (!L) L = [-14 - s * 5, -13]; if (!Rr) Rr = [14 - s * 5, -13];
    var h = { look: o.look, ly: o.ly, eye: o.eye }, k = o.dancer || F ? 0 : io(hv);
    if (k > 0) {
      var wv = [free * (21 + 3.500 * Math.sin(clock * 11)), -41], q = free > 0 ? Rr : L, n = [mix(q[0], wv[0], k), mix(q[1], wv[1], k)];
      if (free > 0) Rr = n; else L = n;
      if (k > .5) h = { look: 0, ly: 0, eye: 'happy' };
    }
    [-1, 1].forEach(function (d) {
      var f = w ? d * s : 0, fx = d * 5.500 + f * 6.500, fy = w ? -Math.max(0, d * Math.cos(o.ph)) * 4 : 0;
      if (o.legs) { fx = o.legs[d > 0 ? 1 : 0][0]; fy = o.legs[d > 0 ? 1 : 0][1] }
      if (o.sit) { fx = d * 6 + Math.sin(clock * 2.200 + d) * 1.500; fy = 1 }
      ln([d * 5.500, -14, fx, fy - 3], 4.800, C.limb); box(fx - 4.500 + (o.look || 0) * 1.200, fy - 4.200, 9, 4.200, 2, C.limb);
    });
    if (o.behind) o.behind();
    if (me) { // cable-knit sweater, shirt collar
      box(-11, -32, 22, 20, 6.500, C.navy); [-5.500, 0, 5.500].forEach(function (v) { ln([v, -27, v - 1.200, -24.500, v + 1.200, -22, v - 1.200, -19.500, v, -16.500], 1.100, C.navy2) }); box(-10, -14.500, 20, 2.500, 1.200, C.navy2);
      c.fillStyle = C.collar; c.beginPath(); c.moveTo(-6, -32.500); c.lineTo(0, -28); c.lineTo(6, -32.500); c.fill();
    } else { box(-11, -32, 22, 20, 6.500, F); box(-5, -26, 10, 7, 2.500, 'rgba(20,40,30,.18)') }
    if (o.shirt > .02) { c.globalAlpha = cl(o.shirt); jersey(0, -32, 0, 1, o.mud || 0); c.globalAlpha = 1 }
    c.save(); c.translate(0, -33 + (o.nod || 0)); c.rotate(o.head || 0);
    if (!o.dancer || Math.cos(o.flip || 0) > 0) { var ay = me && !o.hatOn && !(o.cap > .5) ? -5 : 0; ln([0, -20, 0, -26 + ay], 1.800, C.limb); dot(0, -27.500 + ay, 2.500, C.gold) }
    if (me && !o.hatOn && !(o.cap > .5)) { if (rear) box(-16, -21, 32, 22, 8.500, C.head) }
    if (rear) { box(-16, -21, 32, 22, 8.500, C.head); ln([-5, -12, 5, -12], 1.500, C.limb); ln([-5, -8, 5, -8], 1.500, C.limb) } else face(h);
    if (me && !o.hatOn && !(o.cap > .5)) hair();
    if (o.cap) hatCap(o.cap); if (o.top) o.top(); c.restore();
    if (o.front) o.front(L, Rr);
    arm(-1, L); arm(1, Rr);
    c.restore();
  }

  // ---------- scenes ----------
  function bed(t, d, asleep, lump, clockSq, ring) {
    var x = X(.3), s = pop(t, d);
    at(x, s, function () {
      shade(0, 46); shade(-58, 10);
      box(-65, -17, 15, 17, 2, C.wood2); box(-66.500, -19, 18, 3.500, 1.500, C.wood); // nightstand
      c.save(); c.translate(-57.500 + (ring ? Math.sin(clock * 70) * 1.600 : 0), -19); c.scale(1 + (1 - clockSq) * .7, clockSq);
      dot(-4, -12.500, 2.600, C.gold); dot(4, -12.500, 2.600, C.gold); dot(0, -6.500, 6.500, C.coral); dot(0, -6.500, 4.600, C.white); ln([0, -9.500, 0, -6.500, 2.200, -5.500], 1.100, C.dark); c.restore();
      if (ring) [-1, 1].forEach(function (k) { ln([-57.500 + k * 10, -31, -57.500 + k * 14, -34], 1.500, C.gold); ln([-57.500 + k * 11, -26, -57.500 + k * 15.500, -26], 1.500, C.gold) });
      box(-44, -38, 6, 38, 3, C.wood2); box(39, -24, 5, 24, 2.500, C.wood2); box(-41, -13, 82, 7, 2, C.wood); box(-39, -21, 79, 10, 4, C.cream);
      box(-37, -27, 27, 9, 4.500, C.white);
      if (asleep) asleep();
      c.fillStyle = C.sage; c.beginPath(); c.moveTo(-14, -11); c.lineTo(-14, -22); c.bezierCurveTo(-8, -24 - lump, 8, -24 - lump, 18, -23 - lump * .35); c.lineTo(38, -22); c.quadraticCurveTo(41, -21, 41, -11); c.closePath(); c.fill();
      c.fillStyle = C.cream; c.beginPath(); c.moveTo(-15, -11); c.lineTo(-15, -22); c.quadraticCurveTo(-11, -24 - lump * .55, -6, -23 - lump * .8); c.lineTo(-7, -11); c.closePath(); c.fill();
    });
  }
  function sleep(t) { // 9.4s, starts by hopping into bed
    var d = 9.4, x = X(.3), out = x + 64, up = sg(t, 6.500, 7.300), inn = sg(t, .5, 1.200);
    var ring = t > 4.100 && t < 5.500, awake = t > 4.300, hit = sg(t, 5.200, 5.500), rise = back(sg(t, 5.700, 6.200)) * (t > 5.700 ? 1 : 0);
    var inBed = inn >= 1 && up <= 0, breathe = Math.sin(clock * 2) * 1.200;
    bed(t, 8.300, inBed && function () {
      c.save(); c.translate(-21, -22 - rise * 9 + (ring ? Math.sin(clock * 50) * .8 : 0)); c.rotate(mix(-.3, 0, rise)); 
      if (t < 5.700 && t > 4.900) { c.save(); c.translate(-8, 20); sleeve = C.collar; arm(-1, [mix(-10, -26, hit) , mix(-40, -31, hit * hit) - 0]); c.restore() }
      face({ look: ring && !hit ? -1 : 0, eye: hv > .3 ? 'sleepy' : t < 4.300 ? 'shut' : ring ? 'wide' : 'sleepy' }); hatCap(1); c.restore();
    }, inBed ? 9 + breathe + rise * 3 : 2, t > 5.450 ? .38 : 1, ring && hit < .9);
    if (inBed && t < 4.100) zzz(x - 4, -46);
    if (inn < 1) bot({ x: mix(out, x - 6, io(inn)), up: 20 * io(inn) + 26 * Math.sin(Math.PI * inn), cap: 1, eye: 'sleepy', tilt: -.5 * inn, look: -.6 });
    if (up > 0) { // hop out, stretch
      var st = bump(t, 7.500, 9.100);
      bot({ x: mix(x - 6, out, io(up)), up: 20 * (1 - io(up)) + 26 * Math.sin(Math.PI * up), cap: 1 - sg(t, 8.700, 9.100), sq: 1 - .16 * bump(t, 7.280, 7.550) + .06 * st, eye: st > .3 ? 'shut' : 'open',
        L: st > .05 ? [mix(-14, -21, st), mix(-13, -44, st)] : null, R: st > .05 ? [mix(14, 21, st), mix(-13, -44, st)] : null });
    }
  }
  function cake(x, y, r, sq) {
    c.save(); c.translate(x, y); c.rotate(r); c.scale(1, sq || 1); oval(0, .9, 8, 2.700, '#c4853a'); oval(0, -.2, 8, 2.400, '#f0c169'); c.restore();
  }
  function cook(t) { // 10s
    var d = 10, sx = X(.74), x = sx - 37, s = pop(t, d - .3), hat = sg(t, .5, .85), off = sg(t, 9.300, 9.700);
    at(sx, s, function () {
      shade(0, 21); c.scale(1, .82); box(-19, -27, 38, 27, 4, C.cream); box(-19, -29, 38, 4, 2, '#4a5a52'); box(-13, -17, 26, 13, 3, '#4a5a52'); box(-10, -14.500, 20, 8, 2, t > .8 ? '#e9a45c' : '#2c3a33');
      [-11, 0, 11].forEach(function (k) { dot(k, -21.500, 1.700, C.coral) });
      if (t > .8 && t < 8.800) for (var i = -2; i < 3; i++) { var f = 2.500 + Math.sin(clock * 17 + i * 2) * 1; c.fillStyle = i % 2 ? C.gold : C.coral; c.beginPath(); c.moveTo(i * 3.500 - 1.800, -29); c.lineTo(i * 3.500, -29 - f - 1.500); c.lineTo(i * 3.500 + 1.800, -29); c.fill() }
    });
    // flips: two clean ones, then one too many
    var f1 = sg(t, 1.700, 2.550), f2 = sg(t, 3, 3.850), f3 = sg(t, 4.300, 5.300), f4 = sg(t, 7.500, 8.200), dip = 0;
    [1.700, 3, 4.300].forEach(function (a) { dip += -3 * bump(t, a - .28, a) + 6 * bump(t, a, a + .3) }); dip -= 2.500 * (bump(t, 2.550, 2.750) + bump(t, 3.850, 4.050));
    var hx = 17, hy = -31 - dip, px = hx + 21, py = hy - 2.500, land = 1 - .5 * bump(t, 5.300, 5.600), top = -33 - 40, plate = back(sg(t, 6.900, 7.250)) * (t > 6.900 ? 1 : 0) * (1 - off);
    var air = f1 > 0 && f1 < 1 || f2 > 0 && f2 < 1 || f3 > 0, look = air && t < 5.300 ? mix(.8, 0, f3) : .8, ly = air ? -1 : .2, eye = 'open';
    if (t > 5.300) { look = 0; ly = t < 6 ? -1.200 : 0; eye = t < 6 ? 'wide' : 'open' } if (t > 6.850) { look = -.7; ly = f4 > 0 && f4 < 1 ? -.8 : .3 } if (t > 8.250) { eye = 'happy'; look = 0; ly = 0 }
    bot({ x: x, look: look, ly: ly, eye: eye, free: -1, hold: 1, sq: 1 - .05 * bump(t, 5.300, 5.600) - .1 * bump(t, 7.200, 7.500), head: -.28 * bump(t, 7.350, 7.850), up: 7 * bump(t, 7.500, 7.850),
      L: plate > .02 ? [mix(-14, -19, plate), mix(-13, -25, plate)] : null, R: [mix(14, hx, cl(s)), mix(-13, hy, cl(s))],
      hatOn: hat >= 1 && off < .15,
      top: function () { if (hat > 0 && off < 1) hatChef(-46 * (1 - hat * hat) - 40 * off * off, (hat < 1 ? 1 : 1 - .3 * bump(t, .85, 1.100)) * land) },
      front: function () {
        if (s > .1) { c.globalAlpha = cl(s * 1.200 - .2); ln([hx - 1, hy, hx + 13, hy + .5], 3, '#71857a'); c.fillStyle = '#71857a'; c.beginPath(); c.moveTo(px - 10, py + .5); c.lineTo(px + 10, py + .5); c.quadraticCurveTo(px + 9, py + 6.500, px + 5, py + 6.500); c.lineTo(px - 5, py + 6.500); c.quadraticCurveTo(px - 9, py + 6.500, px - 10, py + .5); c.fill(); c.globalAlpha = 1 }
        if (plate > .02) oval(-21, -28, 10 * plate, 2.800, C.white);
        if (t > .9 && off < 1) { var q;
          if (f3 <= 0) { var u = f1 > 0 && f1 < 1 ? f1 : f2 > 0 && f2 < 1 ? f2 : 0; q = [px, py - 1 - 36 * 4 * u * (1 - u), u * TAU, 1] }
          else if (f3 < 1) q = [mix(px, 0, f3), mix(py - 1, top - 1.500, f3) - 4 * 30 * f3 * (1 - f3), f3 * TAU * 1.500 + 0, 1];
          else if (f4 <= 0) q = [0, top + 8 * (1 - land), Math.sin(t * 14) * .09 * (1 - sg(t, 5.300, 6.400)), 1];
          else q = [mix(0, -21, f4), mix(top, -30, f4) - 4 * 16 * f4 * (1 - f4), -f4 * TAU, 1];
          c.globalAlpha = 1 - off; cake(q[0], q[1], q[2], sg(t, .9, 1.100)); c.globalAlpha = 1 }
      } });
  }
  function puddle(k, a) { if (k < .02) return; var x = X(.36) + 52; c.globalAlpha = a; oval(x, -.5, 24 * k, 3.400 * Math.min(1, k * 1.300), '#b98048'); oval(x - 6 * k, -1.300, 9 * k, 1.100 * k, '#d9a873'); c.globalAlpha = 1 }
  function clean(t) { // 6s: mops up the tea until the floor sparkles
    var x = X(.36), px = x + 52, u = sg(t, .5, 3.400) * 4, mopping = u > 0 && u < 4, st = mopping ? Math.sin(u * TAU) : 0, have = back(sg(t, .05, .4)) * (1 - sg(t, 5.200, 5.500)), tip = 34 + st * 15, done = t > 3.700, i;
    puddle(1 - io(u / 4), 1);
    bot({ x: x + st * 2.500, look: done && t > 4.300 ? 0 : .9, ly: done && t > 4.300 ? 0 : .8, eye: done ? 'happy' : 'open', free: -1, hold: 1, tilt: st * .05, nod: done ? Math.sin(t * 9) * .8 : 0, up: 5 * bump(t, 3.750, 4.050),
      L: have > .1 ? [6, -27] : null, R: have > .1 ? [15, -19] : null,
      front: function () {
        if (have < .05) return; c.save(); c.globalAlpha = cl(have); ln([3, -32, tip - 1, -7], 2.600, C.wood); c.translate(tip, 0); box(-4, -9, 8, 3.500, 1.500, C.sage);
        for (var n = -3; n < 4; n++) ln([n * 1.100, -6, n * 2.400 - st * 2.500, 0], 2, n % 2 ? C.white : C.line); c.restore();
      } });
    for (i = 0; i < 3; i++) { // sparkles
      var k = bump(t, 3.500 + i * .28, 4.400 + i * .28) * 6, sx = px + [-4, 15, 4][i], sy = [-7, -11, -20][i]; if (k < .3) continue;
      c.fillStyle = C.white; c.beginPath(); c.moveTo(sx, sy - k); c.quadraticCurveTo(sx, sy, sx + k, sy); c.quadraticCurveTo(sx, sy, sx, sy + k); c.quadraticCurveTo(sx, sy, sx - k, sy); c.quadraticCurveTo(sx, sy, sx, sy - k); c.fill();
    }
  }
  function ball(x, y, rot, sx) {
    c.save(); c.translate(x, y); c.scale(sx || 1, 2 - (sx || 1)); c.rotate(rot); dot(0, 0, 6.500, C.white); dot(0, 0, 2.200, C.dark);
    for (var n = 0; n < 5; n++) { var a = n * TAU / 5; ln([Math.cos(a) * 2, Math.sin(a) * 2, Math.cos(a) * 4.400, Math.sin(a) * 4.400], .9, '#7d8f86'); dot(Math.cos(a) * 5.500, Math.sin(a) * 5.500, 1.200, C.dark) } c.restore();
  }
  function hitWall(x, y, u, s) { if (u <= 0 || u >= 1) return; c.globalAlpha = 1 - u; [-.8, 0, .8].forEach(function (a) { var p = 6 + u * 9; ln([x - s * Math.cos(a) * p, y + Math.sin(a) * p, x - s * Math.cos(a) * (p + 5), y + Math.sin(a) * (p + 5)], 1.800, C.gold) }); c.globalAlpha = 1 }
  function soccer(t) { // passing with a friend, until one shot goes off both edges of the panel
    var d = 10.8, x = X(.27), fx = X(.78), foot = x + 18, ff = fx - 18, wr = W - 6.500, wl = 6.500, mine = [1.900, 3.500, 5.100], his = [2.700, 4.300, 5.900], hh = [16, 26, 38], P = 6.700, i;
    var bx = foot, by = 0, sq = 1, kick = 0, wind = 0, fk = 0, fw = 0;
    if (t < 1.700) { var q = sg(t, .9, 1.600); by = q < .55 ? 92 * (1 - q * q / .3025) : 13 * Math.sin(Math.PI * (q - .55) / .45) }
    mine.concat([P]).forEach(function (k) { var g = t - k; if (g > -.3 && g < 0) wind = Math.min(1, (g + .3) / .15); if (g >= 0 && g < .4) kick = Math.sin(Math.PI * g / .4) });
    his.forEach(function (k) { var g = t - k; if (g > -.22 && g < 0) fw = Math.min(1, (g + .22) / .12); if (g >= 0 && g < .4) fk = Math.sin(Math.PI * g / .4) });
    [0, 1, 2].forEach(function (n) {
      var a = sg(t, mine[n], mine[n] + .65), b = sg(t, his[n], his[n] + .65), h = hh[n];
      if (t >= mine[n] && t < his[n]) { bx = mix(foot, ff, a); by = h * 4 * a * (1 - a) }
      else if (t >= his[n] && t < his[n] + .8) { bx = mix(ff, foot, b); by = (h + 6) * 4 * b * (1 - b) }
    });
    var T1 = P + .3, T2 = T1 + .8, T3 = T2 + .45; // over the friend, right edge, left edge, back of the head
    if (t >= P) {
      if (t < T1) { var a1 = sg(t, P, T1); bx = mix(foot, wr, a1); by = 62 * Math.sin(a1 * Math.PI / 2) }
      else if (t < T2) { var a2 = sg(t, T1, T2); bx = mix(wr, wl, a2); by = mix(62, 58, a2) + 130 * a2 * (1 - a2) }
      else if (t < T3) { var a3 = sg(t, T2, T3); bx = mix(wl, x - 18, a3); by = mix(58, 38, a3) + 30 * a3 * (1 - a3) }
      else { var a4 = sg(t, T3, T3 + 1.300); bx = mix(x - 18, x - 52, 1 - Math.pow(1 - a4, 2)); by = a4 < .4 ? mix(38, 0, a4 * a4 / .16) + 40 * a4 * (1 - a4 / .4) : a4 < .75 ? 12 * Math.sin(Math.PI * (a4 - .4) / .35) : 0 }
      hitWall(wr, -68.500, sg(t, T1, T1 + .3), 1); hitWall(wl, -64.500, sg(t, T2, T2 + .3), -1);
    }
    // the friend jogs in, plays, ducks, laughs, jogs off
    var inn = sg(t, .1, 1.300), off = sg(t, 9.400, 10.700), px = off > 0 ? mix(fx, W + 34, off) : mix(W + 34, fx, inn), jog = inn < 1 || off > 0, laugh = t > T3 && !off, wave = t > 1.250 && t < 1.750, duck = bump(t, P + .05, P + .55);
    bot({ friend: C.gold, x: px, ph: jog ? t * 13 : null, look: off > 0 ? .9 : -.9, ly: duck > .1 ? -1.200 : 0, eye: laugh ? 'happy' : duck > .1 ? 'wide' : 'open', sq: 1 - .24 * duck, up: laugh ? Math.abs(Math.sin(t * 11)) * 2.500 : 0, nod: laugh ? Math.sin(t * 22) * .7 : 0,
      legs: jog ? null : fk ? [[mix(-6, -22, fk), -9 * fk], [5.500, 0]] : fw ? [[mix(-5.500, 7, fw), -5 * fw], [5.500, 0]] : null, tilt: fk * .12, L: wave ? [-20, -40 + Math.sin(t * 16) * 3] : laugh ? [-4, -18] : null, R: laugh ? [4, -18] : null });
    var bonk = sg(t, T3, T3 + .18) * (1 - io(sg(t, T3 + .7, T3 + 1.200))), proud = t > T1 + .1 && t < T3, dizzy = t > T3 && t < T3 + 1.300, look = t > T3 + 1.300, mud = Math.min(1, .16 * his.filter(function (k) { return t > k + .65 }).length) + .55 * sg(t, T3, T3 + .15);
    var ready = !proud && !dizzy && !look, out = 1 - sg(t, d - .5, d - .2);
    c.globalAlpha = .22 * out; oval(bx, 0, Math.max(3, 7 - by * .05), 2, '#0a1912'); c.globalAlpha = t > .9 ? out : 0; ball(bx, -by - 6.500, bx / 7, sq); c.globalAlpha = 1;
    bot({ x: x + bonk * 5, shirt: sg(t, .05, .3), mud: mud, up: (proud ? Math.abs(Math.sin(t * 9)) * 6 : 0) + 7 * bump(t, .05, .35), sq: 1 - .2 * bump(t, T3, T3 + .25), tilt: kick * -.12 + (kick ? 0 : wind * .08) + bonk * .3,
      look: ready ? .9 : 0, ly: look ? 1.500 : 0, eye: dizzy ? 'dizzy' : proud ? 'happy' : look && t > d - .9 ? 'sleepy' : 'open', legs: kick ? [[-5.500, 0], [mix(6, 22, kick), -9 * kick]] : wind ? [[-5.500, 0], [mix(5.500, -7, wind), -5 * wind]] : null,
      L: proud ? [-21, -44] : dizzy ? [-19, -40] : kick ? [-3, -24] : look ? [-9, -20] : [-17, -20], R: proud ? [21, -44] : dizzy ? [19, -40] : kick ? [18, -30] : look ? [9, -20] : [17, -20], hold: ready ? 0 : 1 });
    if (dizzy) for (i = 0; i < 4; i++) { var an = clock * 5 + i * TAU / 4; txt('\u2605', x + 6 + Math.cos(an) * 19, -66 + Math.sin(an) * 4.500, 9, 1 - sg(t, T3 + 1.050, T3 + 1.300), C.gold) }
  }
  function laundry(t) { // 10s: the jersey goes in muddy and comes out clean, and very small
    var d = 10, wx = X(.74), x = wx - 41, s = pop(t, d - .3), spin = sg(t, 1.300, 5.200) * (1 - sg(t, 5.700, 6)), amp = spin * spin * (1 + 1.500 * sg(t, 3.200, 5.200)), sh = Math.sin(clock * 46) * amp * 1.200, hop = sg(t, 3.600, 4.200) * (1 - sg(t, 5.600, 5.800)) * Math.abs(Math.sin(clock * 15)) * 4.500;
    var toss = sg(t, .65, 1.100), open = Math.max(io(sg(t, 6.300, 6.600)), 1 - io(sg(t, 1.100, 1.300))), away = io(sg(t, 7.050, 7.600)) * 24, hold = io(sg(t, 3.600, 4)) * (1 - io(sg(t, 5.900, 6.200))), got = io(sg(t, 7.050, 7.500)), reach = io(sg(t, 6.600, 7)), end = sg(t, 9.500, 9.800);
    at(wx + sh, s, function () {
      shade(-sh, 24); c.save(); c.translate(0, -hop); c.rotate(sh * .012);
      box(-22, -45, 44, 44, 5, C.white); box(-22, -45, 44, 10, 4, C.line); dot(-15, -40, 2, C.sage); dot(-9, -40, 2, C.sage); box(4, -42.500, 14, 5, 2, C.dark); dot(8, -40, 1.100, spin > 0 && clock % .5 < .25 ? C.gold : '#4d6a5c');
      box(-18, -1.500, 7, 2.500, 1, '#7f938a'); box(11, -1.500, 7, 2.500, 1, '#7f938a');
      dot(0, -19, 14, '#b7c9bf'); dot(0, -19, 11, C.dark); c.save(); c.beginPath(); c.arc(0, -19, 11, 0, TAU); c.clip();
      if (open < .5 && t < 6.200) { c.fillStyle = 'rgba(147,185,203,.75)'; c.beginPath(); c.moveTo(-12, -14 + Math.sin(clock * 8) * 2); c.quadraticCurveTo(0, -19, 12, -14 - Math.sin(clock * 8) * 2); c.lineTo(12, -7); c.lineTo(-12, -7); c.fill() }
      c.translate(0, -19); c.rotate(sg(t, 1.300, 5.900) * 54); if (t > 1.080 && t < 7) jersey(1, -6, .3, .62, 1 - sg(t, 2, 4.500)); for (var f = 0; f < 5 && t > 1.500 && t < 6; f++) { c.rotate(1.300); dot(8.500, 0, 2 + f % 2, 'rgba(251,250,245,.75)') } c.restore();
      if (open > .02) { c.fillStyle = 'rgba(183,201,191,.9)'; c.beginPath(); c.ellipse(-14 - 3 * open, -19, Math.max(2, 14 * Math.abs(1 - open * .82)), 14, 0, 0, TAU); c.fill() }
      c.restore();
    });
    if (t > 5.900 && t < 6.900) txt('ding!', wx + 2, -54 - 9 * sg(t, 5.900, 6.900), 12, bump(t, 5.900, 6.900) * 1.500, C.gold);
    var circ = spin > .1 && hold < .3, ang = clock * 9, q = got > .95 && t > 7.900;
    bot({ x: x - away + hold * 4 + sh * hold * .8, shirt: t < .65 ? 1 : 0, mud: 1, look: circ ? .7 + .3 * Math.cos(ang) : t < 7.900 ? .9 : t < 8.700 ? .6 : 0, ly: circ ? .4 + .8 * Math.sin(ang) : got > .5 ? -.7 * (t < 8.700 ? 1 : 0) : .3, eye: hold > .5 ? 'wide' : 'open', free: -1, hold: 1, tilt: .08 * hold + .1 * reach * (1 - got), nod: hold * Math.sin(clock * 46) * .8, up: hold * hop * .5,
      L: hold > .02 ? [mix(-14, 9, hold), mix(-13, -22, hold)] : t > 8.700 && end < 1 ? [-20, mix(-13, -29, bump(t, 8.700, 9.600))] : null,
      R: got > 0 ? [mix(28, 19, got) * (1 - end) + 14 * end, mix(-18, -41, got) * (1 - end) - 13 * end] : reach > 0 ? [mix(14, 28, reach), mix(-13, -18, reach)] : hold > .02 ? [mix(14, 26, hold), mix(-13, -30, hold)] : null,
      front: function (L, Rr) { if (t > 7 && end < 1) jersey(Math.min(27, Rr[0]) + 1, Rr[1] + 1, Math.sin(t * 5) * .12 * got, .5 * (1 - end), 0) } });
    if (toss > 0 && toss < 1) jersey(mix(x, wx, toss), mix(-32, -26, toss) - 34 * Math.sin(Math.PI * toss), toss * 5, mix(1, .6, toss), 1);
    bubble('?', x - away - 14, -66, back(sg(t, 7.900, 8.200)) * (t > 7.900 ? 1 : 0) * (1 - sg(t, 9.200, 9.400)));
  }
  var ran = 0;
  function work(t, first) { // runs something on the computer, and the network reacts
    if (t > 3) t += 2.200; // skip some typing
    var d = 10.400, x = X(.36), s = pop(t, d), type = t > 1 && t < 5.600, oops = t > 8.150, tip = io(sg(t, 7.350, 7.600)), enter = bump(t, 5.700, 6.100), win = sg(t, 6.900, 7.200) * (1 - sg(t, 7.950, 8.150)), w = Math.sin(clock * 5) * .5 + .5, k = cl(s);
    at(x, s, function () { box(-15, -44, 30, 40, 9, C.sage); ln([0, -8, 0, -2], 4, '#4a5a52'); ln([-10, -1.500, 10, -1.500], 3, '#4a5a52') });
    if (first) ran = 0; if (t > 6 && !ran) { ran = 1; net.tapRandom() }
    var y = [0, 1].map(function (i) { return type ? Math.max(0, Math.sin(clock * 19 + i * 2.800)) * 4 : 0 });
    bot({ x: x, up: 10 * k + 5 * Math.abs(Math.sin(t * 8)) * win, noShade: k > .5, look: type ? Math.sin(t * 1.900) * .35 : oops ? 1 : 0, ly: type || t < 5.700 ? .7 : oops ? 1 : t < 6.900 ? -1.200 : 0, eye: oops ? 'wide' : win > .3 ? 'happy' : t > 6 && t < 6.900 ? 'wide' : 'open', nod: type ? Math.sin(clock * 9.500) * .5 : 0,
      L: win > .02 ? [-21, mix(-22, -44, win)] : oops ? [-12, -32] : [mix(-14, -9, k), mix(-13, -24, k) - y[0]], R: win > .02 ? [21 + 5 * bump(t, 7.150, 7.500), mix(-22, -44, win) + 20 * bump(t, 7.150, 7.500)] : oops ? [12, -32] : [mix(14, 9, k), mix(-13, -24, k) - y[1] - 14 * bump(t, 5.550, 5.850)] });
    at(x, s, function () {
      shade(0, 40); box(-36, -26, 72, 5, 2, C.wood); box(-32, -21, 4.500, 21, 1.500, C.wood2); box(27.500, -21, 4.500, 21, 1.500, C.wood2);
      c.globalAlpha = .07 + .04 * w; oval(0, -44, 24, 13, '#dff5ff'); c.globalAlpha = 1;
      box(-14, -39.500, 28, 14, 2.500, '#4c6358'); dot(0, -32.500, 2, C.gold); box(-17, -27, 34, 2, 1, '#7f948a');
      c.save(); c.translate(30, -26); c.rotate(tip * 1.450); c.translate(-30, 26);
      box(22, -33, 8, 7.500, 1.500, C.coral); c.strokeStyle = C.coral; c.lineWidth = 1.500; c.beginPath(); c.arc(21.500, -29.500, 2.400, 1.600, 4.700); c.stroke(); c.restore();
      if (t > 7.550 && t < 9.200) { var fl = sg(t, 7.550, 7.850), en = sg(t, 8.700, 9.200); ln([37, -25, 39.500, -23 + 0, 40, mix(-23, 0, fl)], 3.200 * (1 - en) + .01, '#b98048') }
      if (!tip) [0, 1].forEach(function (i) { var u = (clock * .35 + i * .5) % 1; c.globalAlpha = Math.sin(Math.PI * u) * .55; ln([24.500 + i * 3, -36 - u * 9, 25.500 + i * 3 + Math.sin(u * 6) * 1.500, -39 - u * 9], 1.200, C.white); c.globalAlpha = 1 });
      box(-31, -29, 13, 3, 1, C.blue); box(-30, -31.500, 11, 2.500, 1, C.cream);
    });
    puddle(back(sg(t, 7.800, 8.900)), 1);
    bubble('***', x + 25, -72, back(sg(t, 6.900, 7.150)) * (t > 6.900 ? 1 : 0) * (1 - sg(t, 7.850, 8)));
    bubble('!', x + 25, -72, back(sg(t, 8.200, 8.400)) * (t > 8.200 ? 1 : 0) * (1 - sg(t, 9.400, 9.600)));
  }
  function read(t) { // 11s: reads until it nods off
    var d = 11, x = X(.66), s = pop(t, d), k = cl(s), on = sg(t, .5, .6) * (1 - sg(t, 9.900, 10)), nod = io(sg(t, 5.800, 7)) * (1 - sg(t, 7.050, 7.150)) + io(sg(t, 7.900, 9)), drop = io(sg(t, 9, 9.350)), have = sg(t, .5, .8);
    at(x, s, function () { // lamp and chair back
      if (on) { var g = c.createRadialGradient(37, -62, 4, 26, -36, 62); g.addColorStop(0, 'rgba(255,222,150,.42)'); g.addColorStop(1, 'rgba(255,222,150,0)'); c.fillStyle = g; c.beginPath(); c.moveTo(28, -66); c.lineTo(-26, 0); c.lineTo(66, 0); c.lineTo(47, -66); c.fill() }
      shade(0, 33); shade(38, 9); ln([38, -1.500, 38, -62], 2.200, C.wood2); ln([31, -1.500, 45, -1.500], 3, C.wood2); c.fillStyle = on ? C.gold : '#b9a77c'; c.beginPath(); c.moveTo(32, -78); c.lineTo(44, -78); c.lineTo(50, -63); c.lineTo(26, -63); c.fill();
      box(-23, -56, 46, 52, 13, '#c97f69');
    });
    var pg = t > .8 && t < 5.800 ? (t % 1.700) / 1.700 : 0, flip = pg > .75 ? (pg - .75) * 4 : 0;
    bot({ x: x, up: 10 * k, sit: k > .6, noShade: k > .5, cap: sg(t, 10.300, 10.700), look: t < 5.800 ? mix(-.7, .7, pg / .75 > 1 ? 1 - flip : pg / .75) : 0, ly: t > 7.050 && t < 7.900 ? 0 : 1.100, eye: t > 9 ? 'shut' : t > 7.050 && t < 7.600 ? 'wide' : nod > .75 ? 'shut' : t > 5.200 ? 'sleepy' : 'open', nod: nod * 4, head: nod * .16,
      L: have ? [mix(-14, -10, have), mix(-13, -22, have) + drop * 8] : null, R: have ? [mix(14, 10, have) + 0, mix(-13, -22, have) + drop * 8 - 5 * Math.sin(Math.PI * flip)] : null,
      front: function () {
        if (have < .1 || t > 10.500) return; c.save(); c.globalAlpha = 1 - sg(t, 10.200, 10.500); c.translate(0, -20 + drop * 7); c.scale(have, have * (1 - drop * .45));
        c.fillStyle = C.blue; c.beginPath(); c.moveTo(0, 7); c.lineTo(-14, 4); c.lineTo(-14, -10); c.lineTo(0, -7); c.lineTo(14, -10); c.lineTo(14, 4); c.fill(); ln([0, -7, 0, 7], 1.200, '#6f97ab');
        if (flip) { c.fillStyle = C.white; c.beginPath(); c.moveTo(0, -7); c.lineTo(mix(12, -12, flip), -10 - 5 * Math.sin(Math.PI * flip)); c.lineTo(mix(12, -12, flip), 2 - 5 * Math.sin(Math.PI * flip)); c.lineTo(0, 5); c.fill() } c.restore();
      } });
    at(x, s, function () { box(-29, -27, 11, 25, 5, '#d98f78'); box(18, -27, 11, 25, 5, '#d98f78'); box(-22, -13, 44, 9, 3, '#d98f78'); box(-24, -3, 5, 3, 1, C.wood2); box(19, -3, 5, 3, 1, C.wood2) });
    if (t > 9.200 && t < 10.500) zzz(x + 12, -58);
  }

  function seminar(t) { // 11.6s: a talk with a question that is not a question
    var d = 11.6, x = X(.36), bx = x + 92, s = pop(t, d), i, q = t > 6.200 && t < 8.700, end = t > 9.200;
    at(bx, s, function () {
      shade(0, 34); ln([-30, 0, -22, -34], 2.400, C.wood2); ln([30, 0, 22, -34], 2.400, C.wood2); box(-51, -96, 102, 66, 4, C.wood); box(-48, -93, 96, 60, 2, C.white);
      c.save(); c.beginPath(); c.rect(-48, -93, 96, 60); c.clip();
      if (t < 3.500) { // network cascade
        var n = [[-34, -72], [-20, -84], [-14, -62], [2, -76], [16, -86], [18, -62], [34, -74]], e = [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [3, 5], [4, 6], [5, 6], [2, 5]], z = [2.700, 2.200, 2.450, 1.800, 2.150, 2.250, 2.700];
        e.forEach(function (p) { ln([n[p[0]][0], n[p[0]][1], n[p[1]][0], n[p[1]][1]], 1.200, t > z[p[0]] || t > z[p[1]] ? '#e3e9e5' : '#9dbcab') });
        n.forEach(function (p, m) { if (t > z[m]) { dot(p[0], p[1], 4, '#cfd8d2'); dot(p[0], p[1], 2.700, C.white) } else dot(p[0], p[1], 4, m === 3 ? C.coral : '#42664f') });
        box(-24, -49, 48, 2.500, 1, '#d5ddd8'); box(-16, -43, 32, 2.500, 1, '#d5ddd8');
      } else if (!end) { // two demand curves, alone and together
        ln([-36, -86, -36, -44, 38, -44], 1.500, '#4a5a52'); var g = io(sg(t, 3.700, 4.500)), h = io(sg(t, 4.700, 5.500));
        c.save(); c.beginPath(); c.rect(-48, -93, 14 + 78 * g, 60); c.clip(); c.strokeStyle = '#7fa891'; c.lineWidth = 2.200; c.beginPath(); c.moveTo(-32, -72); c.quadraticCurveTo(-20, -50, 32, -47); c.stroke(); c.restore();
        c.save(); c.beginPath(); c.rect(-48, -93, 14 + 78 * h, 60); c.clip(); c.strokeStyle = C.coral; c.lineWidth = 2.200; c.beginPath(); c.moveTo(-28, -85); c.quadraticCurveTo(-8, -58, 35, -52); c.stroke(); c.restore();
        if (h > .9) { ln([-15, -60, -8, -67], 1.500, '#4a5a52'); ln([-12, -67, -8, -67, -8, -63], 1.500, '#4a5a52') }
      } else { c.fillStyle = '#42664f'; c.font = '600 14px "Source Serif 4",Georgia,serif'; c.textAlign = 'center'; c.fillText('Thank you!', 0, -59) }
      c.restore();
    });
    var pt = t > .8 && !end && !(q && t > 6.500), wag = Math.sin(t * 3.200) * 3;
    bot({ x: x, look: q ? 1 : end ? 0 : Math.sin(t * 1.300) > .2 ? .9 : 0, ly: q ? .6 : pt ? -.4 : 0, eye: end ? 'happy' : q && t > 7.300 ? 'sleepy' : 'open', free: -1, hold: 1, nod: q && t > 7.300 ? Math.abs(Math.sin(t * 5)) * 1.500 : 0, sq: end ? 1 - .14 * bump(t, 9.500, 10.300) : 1,
      L: pt ? [-16 + wag * .6, -23 + wag] : q ? [-5, -17] : null, R: pt ? [21, -34 + wag * .5] : q ? [5, -17] : null, front: function () { if (pt) ln([20, -34 + wag * .5, 41, -48 + wag * 1.800], 2, C.wood) } });
    [[56, C.blue], [88, C.gold], [120, '#c3a7cf']].forEach(function (a, k) { // the audience, from behind
      at(x + a[0], back(sg(t, .2 + k * .1, .6 + k * .1)) * (1 - io(sg(t, d - .4, d))), function () {
        var bob = end ? Math.abs(Math.sin(t * 9 + k)) * 2.500 : k === 1 && q && t > 7.600 ? Math.sin(t * 2) : 0; c.translate(0, -bob);
        box(-9, -7, 18, 9, 4, a[1]); if (k === 2 && t > 5.700 && t < 8.700) { ln([8, -5, 12, -25 + Math.sin(t * 8)], 3.400, a[1]); dot(12, -26 + Math.sin(t * 8), 2.700, C.head) }
        if (end) [-1, 1].forEach(function (e) { dot(e * (3 + 3 * Math.abs(Math.sin(t * 14 + k))), -23, 2.500, C.head) });
        ln([0, -20, 0, -24], 1.500, C.limb); dot(0, -25, 1.900, a[1]); box(-9.500, -21, 19, 14, 5.500, C.head); ln([-3, -15, 3, -15], 1.200, C.limb); ln([-3, -12, 3, -12], 1.200, C.limb);
      }) });
    say('More of a comment\u2026', x + 126, -30, q ? back(sg(t, 6.200, 6.450)) * (1 - sg(t, 8.500, 8.700)) : 0);
  }
  function letter(t) { // 7.4s: the editor has written
    var d = 7.4, x = X(.74) - 65, fall = io(sg(t, .2, 1.500)), open = sg(t, 2, 2.300), ey = mix(-120, -25, fall), sway = Math.sin(t * 5) * 13 * (1 - fall), yes = t > 4.100, out = 1 - sg(t, 6.800, 7.100), tense = t > 2.300 && !yes, i;
    bot({ x: x, look: t < 1.500 ? sway / 16 : 0, ly: t < 1.500 ? -1.200 + fall : yes ? 0 : 1, eye: yes ? 'happy' : tense ? 'wide' : 'open', hold: 1, tilt: tense ? Math.sin(clock * 38) * .012 : 0, up: yes && out > .5 ? Math.abs(Math.sin(t * 8)) * 8 : 0,
      L: yes ? [-21, -44] : fall > .85 && out > .1 ? [-9, -24] : null, R: yes ? [19, -42] : fall > .85 && out > .1 ? [9, -24] : null,
      front: function () { if (fall < 1 || out <= 0) return; c.save(); c.globalAlpha = out; if (yes) { c.translate(21, -50); c.rotate(.15) } else c.translate(0, -25);
        if (open > 0) { box(-8, -11 * open - 1, 16, 12 * open + 6, 1.200, C.white); [-8, -5, -2, 1].forEach(function (v, n) { if (open === 1) box(-5.500, v, n === 3 ? 6 : 11, 1.300, .5, '#b9c6be') }) } else { box(-10, -7, 20, 13, 1.500, C.cream); ln([-9, -6, 0, 0, 9, -6], 1.200, C.wood); dot(0, 0, 2, C.coral) } c.restore() } });
    if (fall < 1) { c.save(); c.translate(x + sway, ey); c.rotate(sway * .02); box(-10, -7, 20, 13, 1.500, C.cream); ln([-9, -6, 0, 0, 9, -6], 1.200, C.wood); dot(0, 0, 2, C.coral); c.restore() }
    say('Revise & resubmit!', x, -76, yes ? back(sg(t, 4.100, 4.400)) * out : 0);
    if (yes) for (i = 0; i < 16; i++) { var u = sg(t, 4.100, 6.500), a = i * 2.400, v = 34 + (i * 37 % 40); c.save(); c.globalAlpha = 1 - sg(u, .7, 1); c.translate(x + Math.cos(a) * v * (1 - Math.pow(1 - u, 2)) * 1.300, Math.min(-1, -48 - Math.abs(Math.sin(a)) * v * 1.200 * u * (1.700 - u * 1.200) + 62 * u * u)); c.rotate(a + u * 9); box(-2, -1.200, 4, 2.400, .5, [C.coral, C.gold, C.blue, C.white][i % 4]); c.restore() }
  }

  // ---------- hello ----------
  var QUIET = 3.6, HELLO = QUIET + 4.3;
  function hello(t) { // nothing at first, a shy peek, a wave, then he walks in
    var u = t - QUIET, a = io(sg(u, 0, .5)) * (1 - io(sg(u, 1.400, 1.650))), b = io(sg(u, 2.100, 2.550)), go = day[1].a(), D = go + 30, w = sg(t, HELLO, HELLO + D / 62);
    if (u < 0) { botX = -60; return 0 }
    if (w > 0) bot({ x: mix(-6, go, w), ph: hover ? null : t * 9.500, tilt: .34 * (1 - sg(t, HELLO, HELLO + .35)), look: .9 });
    else if (u < 1.700) bot({ x: mix(-40, -15, a), tilt: .42 * a, look: u > .85 ? .2 : 1, eye: 'open' });
    else bot({ x: mix(-40, -6, b), tilt: .34 * b, look: .3, eye: u > 2.700 ? 'happy' : 'open', R: b > .6 ? [18, -43 + Math.sin(u * 13) * 3.500] : null });
    return w;
  }

  // ---------- the break ----------
  var BACK = 5.2;
  function startDance() {
    from = botX; var d = W - from > from ? 1 : -1; to = Math.max(26, Math.min(W - 26, from + d * 84)); dance = .001;
  }
  function danceLength() { return BACK + Math.abs(to - from) / 95 }
  function breakdance(t) {
    var o = seen || {}, d = to > from ? 1 : -1, u0 = o.up || 0, hat = o.hatOn ? 17 : o.cap ? 12 : 0, i, P = { dancer: 1, x: to, eye: 'happy', cap: o.cap, shirt: o.shirt, mud: o.mud, hatOn: o.hatOn, top: o.hatOn && function () { hatChef(0, 1) } };
    var beat = clock * 8;
    if (t < .25) { var w = io(t / .25); P.x = from - d * 7 * w; P.up = u0; P.sq = 1 - .2 * w; P.look = d; P.eye = 'wide' } // wind up
    else if (t < .85) { // boost
      var u = (t - .25) / .6, e = 1 - Math.pow(1 - u, 3); P.x = mix(from - d * 7, to, e); P.up = u0 * (1 - e) + (u0 ? 14 * Math.sin(Math.PI * Math.min(1, u * 1.5)) : 0); P.tilt = -d * .42 * (1 - u * u); P.look = d; P.legs = [[-5.5 + (d > 0 ? 0 : -9), 0], [5.5 + (d > 0 ? 9 : 0), 0]];
      P.L = [-20, -30]; P.R = [20, -30];
      for (i = 0; i < 4; i++) { c.globalAlpha = (1 - u) * .7; ln([P.x - d * (20 + i % 2 * 5), -10 - i * 11, P.x - d * (20 + (1 - e) * 60 + i % 2 * 12), -10 - i * 11], 2, C.gold); c.globalAlpha = 1 }
    } else if (t < 2.1) { // toprock
      var b = Math.sin(beat), z = Math.abs(b); P.up = 5 * z; P.sq = 1 - .08 * (1 - z); P.tilt = b * .1; P.look = b * .8;
      P.L = b > 0 ? [-2, -24] : [-22, -34]; P.R = b > 0 ? [22, -34] : [2, -24]; P.legs = [[-6 + (b > 0 ? 9 * b : 0), b > 0 ? -2 : 0], [6 + (b < 0 ? 9 * b : 0), b < 0 ? -2 : 0]];
    } else if (t < 2.45) { var f = io((t - 2.1) / .35); P.flip = d * Math.PI * f; P.up = 20 * Math.sin(Math.PI * f) + hat * f; P.L = [-20, -38]; P.R = [20, -38] } // over it goes
    else if (t < 3.9) { // headspin
      var q = (t - 2.45) / 1.45, sp = 34 * (q - q * q * .35) + .001, s1 = 13 + 3 * Math.sin(beat); P.flip = Math.PI; P.up = hat; P.turn = sp; P.tilt = Math.sin(clock * 9) * .05; P.legs = [[-s1 - 5, -3], [s1 + 5, -3]]; P.L = [-20, -26]; P.R = [20, -26];
      c.strokeStyle = C.gold; c.lineWidth = 1.6; c.globalAlpha = .55; [0, 1].forEach(function (k) { c.beginPath(); c.ellipse(to, -4 - k * 3, 23 + k * 5, 4.5, 0, sp + k * 2.5, sp + k * 2.5 + 1.8); c.stroke() }); c.globalAlpha = 1;
    } else if (t < 4.5) { // freeze
      var g = back(sg(t, 3.9, 4.1)); P.flip = Math.PI - d * .5 * g; P.up = hat + 1; P.legs = [[-17, -8], [9, 1]]; P.L = [-20, -42]; P.R = [20, -42]; if (d < 0) P.legs = [[-9, 1], [17, -8]];
      for (i = 0; i < 5; i++) { var an = -Math.PI * (.12 + i * .19), rr = 38 + 8 * sg(t, 3.95, 4.4); c.globalAlpha = 1 - sg(t, 4.2, 4.5); ln([to + Math.cos(an) * rr, -26 + Math.sin(an) * rr, to + Math.cos(an) * (rr + 6), -26 + Math.sin(an) * (rr + 6)], 2, C.gold); c.globalAlpha = 1 }
    } else if (t < 4.8) { var v = io((t - 4.5) / .3); P.flip = mix(Math.PI - d * .5, d > 0 ? 0 : TAU, v); P.up = 22 * Math.sin(Math.PI * v) + hat * (1 - v) } // kick up
    else if (t < BACK) { var m = sg(t, 4.8, 4.95); P.sq = 1 - .18 * Math.sin(Math.PI * m); P.L = [-21, -44]; P.R = [21, -44]; P.look = 0 } // ta-da
    else { var n = cl((t - BACK) / (Math.abs(to - from) / 95)); P.x = mix(to, from, n); P.ph = t * 17; P.look = -d; P.eye = 'open'; P.up = u0 * io(sg(n, .8, 1)) }
    bot(P);
    if (t > .9 && t < 4.8) for (i = 0; i < 3; i++) { var y = (clock * .7 + i / 3) % 1; txt(i % 2 ? '\u266B' : '\u266A', to + (i - 1) * 25 + Math.sin(y * 7) * 4, -62 - y * 34, 14, Math.sin(Math.PI * y), C.gold) }
  }

  // ---------- the day ----------
  function near(f, o) { return function () { return X(f) + o } }
  var day = [
    { f: sleep, d: 9.4, a: near(.3, 64), b: near(.3, 64) },
    { f: cook, d: 8.74, s: [2.76, 1.26], a: near(.74, -37), b: near(.74, -37) },
    { f: work, d: 8.2, a: near(.36, 0), b: near(.36, 0) },
    { f: clean, d: 6, a: near(.36, 0), b: near(.36, 0) },
    { f: seminar, d: 10.6, s: [7.4, 1], a: near(.36, 0), b: near(.36, 0) },
    { f: soccer, d: 10.8, a: near(.27, 0), b: near(.27, 0), muddy: 1 },
    { f: laundry, d: 8.4, s: [2.6, 1.6], a: near(.74, -41), b: near(.74, -65) },
    { f: letter, d: 7.4, a: near(.74, -65), b: near(.74, -65) },
    { f: read, d: 9.3, s: [2.5, 1.7], a: near(.66, 0), b: near(.66, 0), sleepy: 1 }
  ];
  var i = 1, t = 0, opening = true, walking = false, fresh = true, last = 0, raf = 0;
  function size() {
    W = band.clientWidth; R = Math.min(W, 400); ox = (W - R) / 2; var d = Math.min(window.devicePixelRatio || 1, 2);
    if (cv.width !== Math.round(W * d)) { cv.width = Math.round(W * d); cv.height = HT * d }
    c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, W, HT); c.translate(0, HT - 5);
  }
  function draw() {
    size(); ghost = dance > 0;
    if (opening) { if (hello(t) >= 1) { opening = false; t = 0 } }
    else if (walking) {
      var a = day[i].b(), b = day[(i + 1) % day.length].a(), D = Math.abs(b - a), u = cl(t / Math.min(D / 44, 3.500));
      bot({ x: mix(a, b, u), ph: hover ? null : t * 8.500, look: b > a ? .9 : -.9, eye: day[i].sleepy ? 'sleepy' : 'open', cap: day[i].sleepy, shirt: day[i].muddy, mud: 1 });
      if (u >= 1) { walking = false; i = (i + 1) % day.length; t = 0; fresh = true }
    } else { var k = day[i].s; day[i].f(k && t > k[0] ? t + k[1] : t, fresh); fresh = false; if (t >= day[i].d) { t = 0; if (Math.abs(day[(i + 1) % day.length].a() - day[i].b()) < 2) { i = (i + 1) % day.length; fresh = true } else walking = true } }
    if (ghost) breakdance(dance);
    var lying = !opening && !walking && i === 0 && t > 1.2 && t < 6.5;
    btn.style.transform = 'translate(' + ((lying ? X(.3) - 22 : botX) - 24).toFixed(1) + 'px,0)';
  }
  function frame(now) {
    var dt = Math.min(.05, (now - (last || now)) / 1000); last = now; clock += dt;
    if (dance) { dance += dt; if (dance >= danceLength()) dance = 0 } else if (!hover) t += dt;
    hv = cl(hv + (hover && !dance ? dt : -dt) * 6); draw(); raf = requestAnimationFrame(frame);
  }
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
    var still = function () { size(); clock = 1; bot({ x: X(.2) }) }; still(); addEventListener('resize', still); btn.hidden = true; return;
  }
  btn.addEventListener('pointerenter', function (e) { if (e.pointerType === 'mouse') hover = true });
  btn.addEventListener('pointerleave', function () { hover = false });
  btn.addEventListener('click', function () { if (dance || opening) return; if (!walking && i === 0 && t > .5 && t < 7.3) { if (t < 4.1) t = 4.1 } else startDance() });
  function run(on) { if (on && !raf) { last = 0; raf = requestAnimationFrame(frame) } else if (!on && raf) { cancelAnimationFrame(raf); raf = 0 } }
  draw();
  if ('IntersectionObserver' in window) new IntersectionObserver(function (e) { run(e[e.length - 1].isIntersecting) }).observe(cv); else run(true);
})();
