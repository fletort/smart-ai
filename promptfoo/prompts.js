// Dynamic Promptfoo prompt that loads the exact refinement skill shipped inside
// the package, so the evaluation suite and the workflow never drift apart.
const fs = require('fs');
const path = require('path');

const SKILL_PATH = path.join(
  __dirname,
  '..',
  'src',
  'smart_ai',
  'defaults',
  'skills',
  'refinement.md',
);

module.exports = async function ({ vars }) {
  const skill = fs
    .readFileSync(SKILL_PATH, 'utf-8')
    .replaceAll('{spec}', vars.spec)
    .replaceAll('{questions}', vars.questions);

  const user = [
    '# Repository context',
    vars.context || '(no repository context)',
    '',
    '# Issue Title',
    vars.title || '(no title)',
    '',
    '# Issue Goal',
    vars.goal || '(no Goal section found)',
    '',
    '# Task',
    'Produce the refinement output now.',
  ].join('\n');

  return [
    { role: 'system', content: skill },
    { role: 'user', content: user },
  ];
};
