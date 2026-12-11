// 빌드 후: App.jsx의 각 경로(/idlefishing-privacy 등)에 index.html 복사본을 만들고 sitemap.xml을 쓴다.
//
// GitHub Pages는 모르는 경로에 404 상태 코드 + 404.html(리다이렉트 트릭)을 준다.
// 브라우저에선 페이지가 뜨지만, 구글 OAuth 동의 화면·스토어 심사 봇처럼 상태 코드만 보는
// 검사기는 "페이지 없음"으로 판단한다(2026-11-14 확인: 모든 정책 페이지가 404).
// 경로마다 진짜 파일을 두면 GitHub Pages가 200으로 바로 서빙한다. 화면 동작은 그대로.
//
// 폴더로 서빙되므로 정식 주소는 슬래시로 끝난다(/about → 301 → /about/).
// 복사본마다 제목과 canonical을 달리해야 검색엔진이 홈의 중복으로 보지 않는다.
const fs = require('fs');
const path = require('path');

const SITE = 'https://playreturns.co.kr';
const root = path.join(__dirname, '..');
const src = path.join(root, 'src');
const app = fs.readFileSync(path.join(src, 'App.jsx'), 'utf8');
const build = path.join(root, 'build');
const index = path.join(build, 'index.html');
const html = fs.readFileSync(index, 'utf8');

// <h1>이 없는 회사 소개 페이지의 제목
const TITLES = {
  about: '회사 소개',
  history: '연혁',
  portfolio: '포트폴리오',
  technology: '기술',
  contact: '문의',
};

const withHead = (title, url) => {
  const out = html
    .replace(/<title>[^<]*<\/title>/, `<title>${title}</title><link rel="canonical" href="${url}"/>`)
    .replace(/(<meta property="og:url" content=")[^"]*/, `$1${url}`);
  if (!out.includes(`<link rel="canonical" href="${url}"/>`)) {
    throw new Error('[static-routes] index.html에서 <title>을 찾지 못함');
  }
  return out;
};

const routes = [...app.matchAll(/path="\/([a-z0-9-]+)" element=\{<(\w+) \/>\}/g)];
for (const [, route, component] of routes) {
  const file = app.match(new RegExp(`import ${component} from '\\./(.+)'`))[1];
  const h1 = fs.readFileSync(path.join(src, `${file}.jsx`), 'utf8').match(/<h1>([^<{]+)<\/h1>/);
  const name = h1 ? h1[1].trim() : TITLES[route];
  if (!name) throw new Error(`[static-routes] /${route} 제목 없음 — <h1>을 두거나 TITLES에 추가`);

  const dir = path.join(build, route);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'index.html'), withHead(`${name} | 플레이리턴즈`, `${SITE}/${route}/`));
}

const homeTitle = html.match(/<title>([^<]*)<\/title>/)[1];
fs.writeFileSync(index, withHead(homeTitle, `${SITE}/`));

const urls = [`${SITE}/`, ...routes.map(([, route]) => `${SITE}/${route}/`)];
fs.writeFileSync(
  path.join(build, 'sitemap.xml'),
  `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls.map((u) => `  <url><loc>${u}</loc></url>`).join('\n')}
</urlset>
`
);
console.log(`[static-routes] ${routes.length}개 경로에 index.html 생성, sitemap.xml ${urls.length}건`);
