// Vector artwork for the two backends. One layout, separate SVG paint servers.
function processor(id, label, light, mid, dim) {
  const paint = name => 'url(#' + id + '-' + name + ')';
  const repeat = (n, draw) => Array.from({length: n}, (_, i) => draw(i)).join('');
  const edges = draw => repeat(4, i => '<g transform="rotate(' + i*90 + ')">' + draw + '</g>');
  const plate = (width, cut = 4) => {
    const a = width - cut;
    return 'M-' + a + ' -' + width + 'H' + a + 'L' + width + ' -' + a +
      'V' + a + 'L' + a + ' ' + width + 'H-' + a + 'L-' + width + ' ' + a +
      'V-' + a + 'Z';
  };
  const plane = (z, shapes) => `<g transform="matrix(1 -.51 1 .51 0 ${z})">${shapes}</g>`;
  const slab = (z, size, depth, face, side, stroke) => {
    const d = plate(size);
    const wall = repeat(depth, n => `<path d="${d}" transform="translate(${depth-n} ${depth-n})"/>`);
    return plane(z, `<g fill="${side}">${wall}</g><path d="${d}" fill="${face}" stroke="${stroke}" stroke-width=".9"/>`);
  };
  const pins = repeat(27, i => {
    const x = i*4.8 - 62.4;
    return `<path d="M${x} 74v6l3 3v5" fill="none" stroke="${paint('metal')}" stroke-width="2.1"/>
      <path d="M${x+3} 85v3" stroke="${i%4 === 0 ? light : '#8294ae'}" stroke-width="1.9"/>`;
  });
  const contacts = repeat(8, i => {
    const x = -47 + i*12.4;
    return `<rect x="${x}" y="66" rx="1" width="7.5" height="4.4" fill="#090d13" stroke="#3c4752" stroke-width=".6"/>
      <path d="M${x+.5} 66.6v2.6m6.5 0v-2.6" stroke="#a1adba" stroke-width="1.2"/>`;
  });
  return `<svg class="processor" aria-hidden="true" viewBox="-175 -101 350 222">
    <defs>
      <linearGradient id="${id}-metal"><stop stop-color="#394354"/><stop offset=".4" stop-color="#c4d1db"/><stop offset=".64" stop-color="#475163"/><stop offset="1" stop-color="#8394a4"/></linearGradient>
      <linearGradient id="${id}-edge" x2="1" y2="1"><stop stop-color="#607185"/><stop offset=".47" stop-color="#1f2a3a"/><stop offset=".51" stop-color="#495568"/><stop offset="1" stop-color="#161f2c"/></linearGradient>
      <linearGradient id="${id}-face" x2=".85" y2="1"><stop stop-color="#293846"/><stop offset=".49" stop-color="#17222d"/><stop offset="1" stop-color="#0a121e"/></linearGradient>
      <linearGradient id="${id}-rim"><stop stop-color="${mid}"/><stop offset=".48" stop-color="${light}"/><stop offset="1" stop-color="${dim}"/></linearGradient>
      <radialGradient id="${id}-halo"><stop stop-color="${mid}" stop-opacity=".52"/><stop offset="1" stop-color="${mid}" stop-opacity="0"/></radialGradient>
      <pattern id="${id}-grid" patternUnits="userSpaceOnUse" width="5" height="5"><path d="M0 5V0H5" stroke="#e4faff" opacity=".09" stroke-width=".6" fill="none"/></pattern>
      <filter id="${id}-glow" x="-35%" y="-50%" width="170%" height="200%"><feGaussianBlur stdDeviation="5"/></filter>
    </defs>
    <ellipse cy="19" rx="175" ry="95" fill="${paint('halo')}"/>
    ${plane(26, '<g>' + edges(pins) + '</g>')}
    ${slab(19, 77, 7, '#172334', paint('edge'), '#7d91a7')}
    ${slab(15, 75, 3, paint('edge'), paint('rim'), light)}
    ${slab(11, 75, 4, '#101927', '#111826', '#7b8d9c')}
    ${plane(10, `<path d="${plate(73)}" fill="none" stroke="${mid}" opacity=".65"/>
      ${edges(contacts + '<circle cx="67" cy="67" r="2.5" fill="#07111e" stroke="#8d99aa" stroke-width=".7"/><path d="M65.8 68.2l2.4-2.4" stroke="#64758a"/>')}`)}
    ${slab(6, 61, 5, paint('metal'), paint('edge'), '#92a3b5')}
    ${plane(3, `<path d="${plate(60)}" fill="none" stroke="${mid}" stroke-width="7" filter="${paint('glow')}"/>`)}
    ${slab(1, 60, 5, light, paint('rim'), light)}
    ${slab(-7, 60, 8, paint('edge'), '#101926', '#99a7b4')}
    ${slab(-12, 57, 5, paint('face'), paint('edge'), light)}
    ${plane(-12, `<path d="${plate(56)}" fill="${paint('grid')}"/>
      <path d="${plate(53)}" fill="none" stroke="${mid}" stroke-width=".65" opacity=".7"/>
      <path d="${plate(51)}" fill="none" stroke="${mid}" stroke-width="5" opacity=".36" filter="${paint('glow')}"/>
      ${edges('<path d="M42 50h5l3-3v-5" stroke="' + light + '" opacity=".9" fill="none"/><path d="M-11 50h22" stroke="#c5d8ff" stroke-width=".6" opacity=".3"/>')}
      <g transform="scale(1 1.35)" font-family="Arial, sans-serif" font-size="${label === 'HIP' ? 34 : 29}" font-weight="bold" text-anchor="middle">
        <text y="10" fill="${mid}" filter="${paint('glow')}">${label}</text>
        <text y="10" fill="${light}">${label}</text>
      </g>`)}
  </svg>`;
}

function circuit() {
  // Traces outside the packages, mirrored about the input bus.
  const tracks = [
    'M-2 12H99L176 89H245','M-2 25H92L164 97H249','M-2 38H85L152 105H240',
    'M45 60H86L139 113H260','M-2 81H95L134 120H238','M-2 92H88L126 130H245',
    'M-2 112H52L66 126H111L126 141H232','M-2 158H80L90 148H185',
    'M-2 170H84L97 157H202','M-2 184H89L106 167H206','M67 217L111 173H275',
    'M124 230L171 183H308','M143 230L181 192H328','M125 0L190 65H243',
    'M178 7L217 46H283','M302 0V28L259 71','M328 0V24L293 59',
    'M385 15L343 57H307','M434 32H398L364 66H329','M537 15H460L400 75H313',
    'M401 205H376L339 168H292','M502 227L455 180H397L374 157H237',
    'M360 235V210L307 157','M315 232V204L291 180','M176 240L212 204H238L269 173'
  ];
  const traces = tracks.map((d,i) => {
    const start = d.match(/^M(-?\d+) (\d+)/);
    return `<path d="${d}" opacity="${.11 + i%4*.04}"/><circle cx="${start[1]}" cy="${start[2]}" r="2.4" opacity=".54"/>`;
  }).join('');
  return ['cuda','hip'].map((side,i) => `<svg aria-hidden="true" class="traces ${side}" viewBox="0 0 600 240" preserveAspectRatio="none">
    <g fill="none" stroke="currentColor" stroke-width="1">${traces}</g>
    <g fill="none" stroke="currentColor" stroke-width="1.25">
      <path opacity=".45" d="M520 104H422L397 129H280M510 136H415L398 153H282"/>
      <path opacity=".9" d="M522 120H419L399 140H272"/>
      <path class="signal" d="M522 120H419L399 140H272"/>
      <circle cx="420" cy="120" r="3" fill="currentColor"/><circle cx="398" cy="154" r="2" fill="currentColor"/>
    </g>
  </svg>`).join('');
}
