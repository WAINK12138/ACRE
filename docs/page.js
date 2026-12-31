const language = document.querySelector('.language');
const video = document.querySelector('video');
const chapters = document.querySelector('.chapters');
const copy = document.querySelector('#copy');
const zh = document.documentElement.lang === 'zh-CN';

function followSection() {
  const section = document.getElementById(location.hash.slice(1));
  language.hash = section ? location.hash : '';
  if (section instanceof HTMLDetailsElement) {
    section.open = true;
    section.scrollIntoView();
  }
}
followSection();
window.addEventListener('hashchange', followSection);

chapters.hidden = false;
for (const button of chapters.querySelectorAll('[data-time]')) {
  button.addEventListener('click', () => {
    video.currentTime = Number(button.dataset.time);
    video.play().catch(() => video.focus());
  });
}
if (!matchMedia('(prefers-reduced-motion: reduce)').matches && !navigator.connection?.saveData) {
  video.play().catch(() => { /* Native controls remain available. */ });
}

copy.hidden = false;
const label = copy.textContent;
let reset;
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
