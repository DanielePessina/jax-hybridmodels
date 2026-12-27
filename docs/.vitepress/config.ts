import { defineConfig } from 'vitepress'

// VitePress configuration for the jaxhybridmodels documentation site.
//
// Keep a flat sidebar per section (Guide, Examples, API), with local search
// and math rendering enabled for the ODE expressions in the examples.
export default defineConfig({
  title: 'jaxhybridmodels',
  description: 'Hybrid models in JAX — trainable predictors composed with user-written ODE dynamics.',
  base: '/jax-hybridmodels/',

  markdown: {
    math: true,
  },

  themeConfig: {
    nav: [
      { text: 'Guide', link: '/guide/getting-started' },
      { text: 'Examples', link: '/examples/' },
      { text: 'API', link: '/api/' },
    ],

    sidebar: {
      '/guide/': [
        { text: 'Getting Started', link: '/guide/getting-started' },
        { text: 'Concepts', link: '/guide/concepts' },
        { text: 'Model interface', link: '/guide/model-interface' },
        { text: 'Profiles and schedules', link: '/guide/profiles-and-schedules' },
        { text: 'Data and buckets', link: '/guide/data' },
        { text: 'Predictors and bounds', link: '/guide/predictors' },
        { text: 'Penalties and bounds', link: '/guide/penalties' },
        { text: 'Training', link: '/guide/training' },
        { text: 'Custom Predictors', link: '/guide/custom-predictors' },
        { text: 'Extending', link: '/guide/extending' },
        { text: 'Ensembles', link: '/guide/ensembles' },
        { text: 'Uncertainty', link: '/guide/uncertainty' },
        { text: 'Saving and loading', link: '/guide/serialization' },
        { text: 'PEtab SciML', link: '/guide/petab' },
        { text: 'Other packages', link: '/guide/other-packages' },
        { text: 'Troubleshooting', link: '/guide/troubleshooting' },
        { text: 'Recommendations', link: '/guide/recommendations' },
      ],
      // One page per example; each documents a plain script in examples/.
      '/examples/': [
        { text: 'Overview', link: '/examples/' },
        { text: 'Harmonic oscillator', link: '/examples/pendulum' },
        { text: 'Crystallisation', link: '/examples/crystallisation' },
        { text: 'Network placement', link: '/examples/network-placement' },
        { text: 'Hybrid ODE', link: '/examples/hybrid-ode' },
        { text: 'Tubular reactor', link: '/examples/tubular-reactor' },
        { text: 'Batch reactor', link: '/examples/batch-reactor' },
        { text: 'Batch reactor RL', link: '/examples/batch-reactor-rl' },
        { text: 'SBML hybrid kinetics', link: '/examples/sbml-hybrid' },
        { text: 'Neural polynomial kinetics', link: '/examples/supersaturation-poly' },
        { text: 'Custom predictor', link: '/examples/custom-predictor' },
        { text: 'Custom training loop', link: '/examples/custom-loop' },
        { text: 'Mechanistic crystallisation', link: '/examples/crystallisation-mechanistic' },
        { text: 'Shelf life', link: '/examples/shelf-life' },
        { text: 'Multiple shooting', link: '/examples/multiple-shooting' },
      ],
      '/api/': [
        { text: 'Overview', link: '/api/' },
        { text: 'Models and results', link: '/api/model' },
        { text: 'Data', link: '/api/data' },
        { text: 'Predictors', link: '/api/predictors' },
        { text: 'Penalties', link: '/api/penalties' },
        { text: 'Profiles', link: '/api/profiles' },
        { text: 'Schedules', link: '/api/schedules' },
        { text: 'Transforms', link: '/api/transforms' },
        { text: 'Solver', link: '/api/solver' },
        { text: 'Training', link: '/api/training' },
        { text: 'Training Kernels', link: '/api/kernels' },
        { text: 'Losses', link: '/api/losses' },
        { text: 'Metrics', link: '/api/metrics' },
        { text: 'Trainable Masks', link: '/api/trainable' },
        { text: 'Prediction', link: '/api/prediction' },
        { text: 'Serialise', link: '/api/serialise' },
        { text: 'UI', link: '/api/ui' },
        { text: 'RNG', link: '/api/rng' },
        { text: 'Inference', link: '/api/inference' },
        { text: 'PEtab', link: '/api/petab' },
      ],
    },

    socialLinks: [
      { icon: 'github', link: 'https://github.com/DanielePessina/jax-hybridmodels' },
    ],

    search: {
      provider: 'local',
    },

    footer: {
      message: 'Free for noncommercial use under the <a href="https://github.com/DanielePessina/jax-hybridmodels/blob/main/LICENSE">PolyForm Noncommercial License 1.0.0</a>.',
    },
  },
})
