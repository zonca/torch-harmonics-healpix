import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';

// Read the Docs builds each version in its own directory, for example /en/latest/
const url = new URL(process.env.READTHEDOCS_CANONICAL_URL ?? 'https://torch-harmonics-healpix.readthedocs.io/en/latest/');
const github = 'https://github.com/zonca/torch-harmonics-healpix';

export default defineConfig({
  site: url.origin,
  base: url.pathname,
  trailingSlash: 'always',
  integrations: [
    starlight({
      title: 'torch-harmonics-healpix',
      description: 'HEALPix maps in torch-harmonics: spherical harmonic transforms and a convolutional network in PyTorch',
      social: [{ icon: 'github', label: 'GitHub', href: github }],
      // the search index needs a processor with AVX: DOCS_SEARCH=off npm run build
      pagefind: process.env.DOCS_SEARCH !== 'off',
      sidebar: ['index', 'tutorial', 'network', 'transforms', 'api'],
    }),
  ],
});
