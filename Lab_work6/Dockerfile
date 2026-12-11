FROM maven:3.9-eclipse-temurin-21

WORKDIR /app
COPY pom.xml ./
COPY src/ src/
RUN mvn -B -q package dependency:copy-dependencies -DincludeScope=runtime

CMD ["java", "-cp", "target/classes:target/dependency/*", "Main"]
