// Orthographic projection. Sweep the mesh from back to front to hide the far side.
(() => {
  const canvas = document.querySelector('#surface');
  const context = canvas.getContext('2d');
  if (!context) return;
  const caption = document.querySelector('#figure-title');
  const area = canvas.closest('figure');
  const surfaces = [
    {
      name: 'Gaussian peaks',
      height: (x, y) =>
        2.9 * Math.exp(-((x - .42)**2 / 1.8 + (y + .62)**2 / 1.6)) +
        1.6 * Math.exp(-((x + 1.77)**2 / 1.35 + (y - .55)**2 / 1.8)) -
        1.12 * Math.exp(-((x - 1.2)**2 / 1.35 + (y - 1.3)**2 / 1.25)),
    },
    {
      name: 'Sine wave',
      height: (x, y) => 1.15 * Math.sin(x * 1.65) * Math.cos(y * 1.65) + .6,
    },
    {
      name: 'Saddle surface',
      height: (x, y) => .19 * (x*x - y*y) + .5,
    },
    {
      name: 'Radial ripples',
      height: (x, y) => {
        const r = 4.5 * Math.hypot(x,y);
        return .38 + 2.55 * (r === 0 ? 1 : Math.sin(r)/r);
      },
    },
  ];
  const angle0 = .65;
  let index = 0;
  let angle = angle0;
  let drag = null;
  let frame;
  const ctx = context;
  const width = 640, height = 460;
  const steps = 46;
  const draw = () => {
    const scale = Math.min(3, Math.max(1.5, canvas.clientWidth / width * (window.devicePixelRatio || 1) * 1.5));
    canvas.width = width * scale;
    canvas.height = height * scale;
    ctx.scale(scale, scale);
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const project = (x,y,z=0) => [
      320 + 65 * (x*cos - y*sin),
      272 + 26 * (x*sin + y*cos) - 64*z,
    ];
    function line(a,b,stroke,thickness=1, dash=[]) {
      ctx.beginPath();
      ctx.setLineDash(dash);
      ctx.moveTo(...a);
      ctx.lineTo(...b);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = thickness;
      ctx.stroke();
    }
    function axis(start,end,name,offsetX,offsetY) {
      const a = Math.atan2(end[1]-start[1], end[0]-start[0]);
      const color = '#53776f';
      line(start,end,color,1);
      for (const sign of [-1,1]) {
        line(end,[end[0]-8*Math.cos(a+sign*.4),end[1]-8*Math.sin(a+sign*.4)],color,1.2);
      }
      ctx.font = 'italic 21px Georgia, serif';
      ctx.fillStyle = '#254c49';
      ctx.fillText(name,end[0]+offsetX, end[1]+offsetY);
    }

    // Reference plane and three axes
    const plane = -1.05;
    for(let k=-3; k<=3; k+=.5) {
      const ink = k%1 ? '#dfe7e0' : '#cddbd3';
      line(project(k,-3,plane),project(k,3,plane),ink,.8);
      line(project(-3,k,plane),project(3,k,plane),ink,.8);
    }
    const ox = Math.sign(cos)||1, oy = Math.sign(sin)||1;
    axis(project(-3.6,0,plane),project(4.04,0,plane),'x',ox*12-5,6);
    axis(project(0,-3.6,plane),project(0,4.04,plane),'y',-oy*12-5,6);
    axis(project(0,0,plane),project(0,0,3.69),'z',-5,-10);
    for (let k=-3; k<=3; k++) {
      line(project(k,-.066,plane),project(k,.066,plane),'#617e75');
      line(project(-.066,k,plane),project(.066,k,plane),'#617e75');
    }
    for (let k=0; k<=3; k++) {
      line(project(-.056,0,k),project(.056,0,k),'#617e75');
    }
    const elevation = surfaces[index].height;
    const grid = [];
    for (let i=0; i<=steps; i++) {
      grid[i]=[];
      const x=(i/steps*6-3) * oy;
      for (let j=0; j<=steps; j++) {
        const y=(j/steps*6-3) * ox;
        const z=elevation(x,y);
        grid[i].push({point:project(x,y,z),z});
      }
    }
    ctx.lineJoin = 'round';
    ctx.setLineDash([]);
    for(let i=0; i<steps; i++) {
      for(let j=0; j<steps; j++) {
        const a = grid[i][j], b = grid[i+1][j], c = grid[i+1][j+1], d = grid[i][j+1];
        // The lit slopes are pale and the opposing sides deepen toward blue-green.
        const shade = Math.max(0, Math.min(1,.23 + (a.z-d.z)*ox*1.7 + (b.z-a.z)*oy*.52 - a.z*.04));
        const color = 'hsl('+(160+shade*9)+', '+(40+shade*6)+'%, '+(96-shade*41)+'%)';
        ctx.beginPath();
        ctx.moveTo(...a.point);
        ctx.lineTo(...b.point);
        ctx.lineTo(...c.point);
        ctx.lineTo(...d.point);
        ctx.closePath();
        ctx.fillStyle=color;
        ctx.fill();
        ctx.strokeStyle=color;
        ctx.lineWidth=.85;
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(...b.point);
        ctx.lineTo(...a.point);
        ctx.lineTo(...d.point);
        ctx.strokeStyle='#107669';
        ctx.lineWidth=.94;
        ctx.stroke();
        if (i===steps-1) line(b.point,c.point,'#146f60',1.3);
        if (j===steps-1) line(c.point,d.point,'#146f60',1.3);
      }
    }
  };
  function schedule() {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(draw);
  }
  function change(step) {
    index = (index + surfaces.length + step) % surfaces.length;
    caption.textContent = surfaces[index].name;
    area.querySelector('.figure-number').textContent = 'Fig. 0' + (index+1);
    angle = angle0;
    schedule();
  }
  area.querySelector('[data-prev]').addEventListener('click', () => change(-1));
  area.querySelector('[data-next]').addEventListener('click', () => change(1));
  canvas.addEventListener('pointerdown', e=>{
    if (!e.isPrimary || e.button!==0) return;
    drag = {x:e.clientX, angle, id:e.pointerId};
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove',e=>{
    if (drag && drag.id===e.pointerId) {
      angle=drag.angle+(e.clientX-drag.x)/canvas.clientWidth*4;
      schedule();
    }
  });
  canvas.addEventListener('lostpointercapture',()=>{drag=null});
  canvas.addEventListener('keydown',e=>{
    if (!['ArrowLeft','ArrowRight','Home'].includes(e.key)) return;
    e.preventDefault();
    if (e.key==='Home') angle=angle0;
    else angle+=e.key==='ArrowLeft' ? -.15 : .15;
    schedule();
  });
  window.addEventListener('resize',schedule);
  draw();
  area.classList.add('interactive');
})();
