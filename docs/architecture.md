# Document intelligence architecture

~~~mermaid
flowchart TD
  A[Streamlit local or OIDC session] --> B[Private workspace]
  B --> C[PDF validation and page extraction]
  C --> D[Original pages, normalized text and quality metadata]
  D --> E[Sections, headings, table rows and child chunks]
  E --> F[Lazy embedding model and FAISS]
  E --> G[Structured records]
  F --> H[Atomic local snapshot]
  G --> H
  B --> Q[User question and relevant history]
  H --> R[Scope and route]
  Q --> R
  R --> N[Count or enumerate by unique ID]
  R --> P[Page, summary or balanced comparison]
  R --> T[Focused or decomposed search]
  T --> V[FAISS]
  T --> W[BM25]
  V --> X[Rank fusion, optional reranker and recovery]
  W --> X
  X --> Y[Bounded evidence prompt]
  P --> Y
  Y --> Z[Consent check and selected provider]
  Z --> J[Provisional stream]
  J --> K[Citation and lexical checks]
  N --> K
  K --> L[Result, coverage and linked pages]
~~~

## Why routing matters

A dense embedding represents meaning as numbers. FAISS finds nearby vectors, so different wording can retrieve the same idea. BM25 independently searches terms and identifiers. Reciprocal rank fusion rewards passages ranked highly by both lists without treating their raw scores as comparable probabilities. An optional cross-encoder examines question and passage together for a bounded set of candidates. A cutoff still applies. A close multi-word match can recover evidence missed by semantic search.

A count is a different operation. The system scans structural records for the requested category in the selected workspace. It groups identifiers, separates conflicting titles, sorts numbers and checks for gaps. The document's stated total and the observed entries are independent evidence. An index reference is only supporting evidence for an ambiguous contents heading when its wording matches uniquely. Missing entries are not filled from their neighbors. These checks cannot determine if a poorly extracted PDF omitted an entire section without leaving a gap.

Page requests filter physical page numbers directly. Printed labels are available when explicitly encoded. Long summaries use extractive reductions within section batches followed by model synthesis of representative passages. Comparisons allocate space per document. The model sees bounded evidence and citations. The response is provisional until local checks finish. Those checks detect invalid IDs and some unsupported terms, not logical entailment.

## සරල සිංහලෙන්

ප්‍රශ්නයේ වචන PDF එකේ තිබෙන විදිහටම ලියන්න අවශ්‍ය නැහැ. වාක්‍යයේ අදහසට සමීප කොටස් සොයන්න FAISS භාවිත කරනවා. BM25 මඟින් විශේෂ වචන සහ අංක වෙනම සොයනවා. මේ සෙවුම් දෙකේ ප්‍රතිඵලවල පිළිවෙළ අනුව අදාළ කොටස් තෝරනවා. අක්ෂර වැරදි කිහිපයක් හඳුනාගන්න පුළුවන්. හැම වැරැද්දක්ම නිවැරදිව හඳුනාගන්න බැහැ.

“නීති කීයක් තියෙනවාද?” කියලා ඇහුවාම පද්ධතිය අදාළ ලේඛනයේ පටුන සහ මාතෘකා බලනවා. එකම අංකය දෙවරක් ගණන් කරන්නේ නැහැ. පොතේ නීති 48ක් තියෙනවා කියලා සඳහන් වුණත් හඳුනාගන්න පුළුවන් වුණේ 45ක් නම්, ඒ වෙනස සහ සොයාගත නොහැකි අංක පෙන්වනවා. උත්තරය ළඟ ඇති මූලාශ්‍රය තෝරා අදාළ පිටුව බලන්න පුළුවන්.

දිග ලේඛනයක් සාරාංශ කරන විට විවිධ කොටස්වලින් වැදගත් වාක්‍ය තෝරනවා. ඉඩ මදි වුණොත් විස්තර අඩු විය හැකියි. පිළිතුර ලියන අතරතුර පෙන්වන්නේ කෙටුම්පතක්. අවසානයේ උපුටා දැක්වීම් පරීක්ෂා කරනවා. ඒ පරීක්ෂාවෙන් සෑම කරුණක්ම සත්‍ය බව සහතික වෙන්නේ නැහැ.

පරීක්ෂණයේදී සිංහල සහ දෙමළ ප්‍රශ්න දෙකට නිවැරදි කොටස් ලැබුණේ නැහැ. එම නිසා භාෂා දෙකටම තවදුරටත් වෙනම පරීක්ෂණ අවශ්‍යයි. පුද්ගලික ලේඛන බාහිර සේවාවකට යැවීමට පෙර අවසරය අවශ්‍යයි.
