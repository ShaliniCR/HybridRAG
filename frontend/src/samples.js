// Sample questions for the FIFA World Cup PDF, grouped by the three question types.
export const SAMPLES = [
  {
    type: 'data',
    label: 'Data',
    hint: 'answered by querying the table',
    questions: [
      'How many matches did Brazil win?',
      'Which year had the most goals?',
      'How many games ended in a draw?',
      'What was the highest-scoring game?',
    ],
  },
  {
    type: 'text',
    label: 'Text',
    hint: 'answered from the document prose',
    questions: [
      'Why was Uruguay chosen to host the first World Cup?',
      'What was the "Maracanazo"?',
      'Who is the only player to win three World Cups?',
      'Who was Jules Rimet?',
    ],
  },
  {
    type: 'hybrid',
    label: 'Hybrid',
    hint: 'needs both the table and the text',
    questions: [
      'Who won the very first World Cup, why was it held there, and what was the final score?',
      'Brazil won a lot of matches. How many exactly, and what made that team so special?',
      'England won in 1966. What was the score of that final, and why was it such a big deal?',
      "Brazil's 1958 team had a teenage star. How many matches did they win that year, and who was he?",
    ],
  },
]

// Where people can read the original PDF the sample questions are about.
export const SAMPLE_DOC = {
  match: /fifa world cup/i,
  url: 'https://drive.google.com/file/d/1hnBgDcBdAI2mKxSKKK4Mg_rlj8H8eWLq/view?usp=sharing',
}
