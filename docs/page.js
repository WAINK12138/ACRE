const language = document.querySelector('.language');
function syncSection() {
  language.hash = location.hash;
}
syncSection();
window.addEventListener('hashchange', syncSection);

const gallery = document.querySelector('.gallery');
const figures = [...gallery.querySelectorAll('figure')];
const controls = gallery.querySelector('.controls');
const choices = [...controls.querySelectorAll('[data-slide]')];
let active = 0;

function showSlide(index) {
  active = (index + figures.length) % figures.length;
  figures.forEach((figure, i) => {
    const current = i === active;
    if (!current) figure.querySelector('video')?.pause();
    figure.hidden = !current;
    choices[i].setAttribute('aria-current', String(current));
  });
}

controls.addEventListener('click', event => {
  const target = event.target.closest('button');
  if (!target) return;
  const { slide, step } = target.dataset;
  showSlide(step ? active + Number(step) : Number(slide));
});
controls.addEventListener('keydown', event => {
  if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
    event.preventDefault();
    showSlide(active + (event.key === 'ArrowRight' ? 1 : -1));
    choices[active].focus();
  }
});

showSlide(0);
gallery.classList.add('enhanced');
controls.hidden = false;

const copy = document.getElementById('copy');
const label = copy.textContent;
const zh = document.documentElement.lang === 'zh-CN';
let reset;
copy.hidden = false;
copy.addEventListener('click', async () => {
  const bibtex = document.getElementById('bibtex');
  try {
    await navigator.clipboard.writeText(bibtex.textContent);
    copy.textContent = zh ? '已复制' : 'Copied';
  } catch {
    window.getSelection().selectAllChildren(bibtex);
    copy.textContent = zh ? '已选中，请复制' : 'Selected for copying';
  }
  clearTimeout(reset);
  reset = setTimeout(() => { copy.textContent = label; }, 2500);
});
